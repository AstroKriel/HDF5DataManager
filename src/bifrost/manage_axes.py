## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import pathlib
import typing

## third-party
import h5py
import numpy
import numpy.typing

## local
from bifrost import (
    _match_values,
    _read_layout,
    _write_layout,
    axis_types,
    layout_rules,
    manage_file,
)

##
## === ADD AND READ
##


def add_axis(
    file_path: pathlib.Path,
    *,
    axis: axis_types.Axis,
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> None:
    """
    Add a new axis.

    Adding an axis that already exists does nothing when its metadata matches and it already stores every given value,
    within `value_tolerance`, so a writer can add it before every fill even after extending it; anything else, or a
    name used by a dataset or group, is refused.
    """
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        member = h5_file.get(axis.name)
        name_is_taken = member is not None
        axis_is_present = isinstance(member, h5py.Dataset) and bool(member.is_scale)
        if axis_is_present:
            _ensure_axis_matches(
                stored_axis=_read_layout.read_axis(
                    h5_file,
                    axis_name=axis.name,
                ),
                axis=axis,
                value_tolerance=value_tolerance,
            )
        elif name_is_taken:
            raise ValueError(
                f"the name `{axis.name}` is already used by a dataset or group; axis names must be unique.",
            )
        else:
            _write_layout.create_h5_axis(
                h5_file,
                axis=axis,
            )


def _ensure_axis_matches(
    *,
    stored_axis: axis_types.Axis,
    axis: axis_types.Axis,
    value_tolerance: axis_types.ValueTolerance,
) -> None:
    value_is_stored = _match_values.get_stored_mask(
        axis_name=axis.name,
        axis_values=stored_axis.values,
        requested_values=axis.values,
        value_tolerance=value_tolerance,
    )
    values_are_stored = bool(numpy.all(value_is_stored))
    if not values_are_stored:
        raise ValueError(
            f"axis `{axis.name}` already exists without {axis.values[~value_is_stored].tolist()}; call `extend_axis` if"
            " they are intended.",
        )
    stored_settings = {
        **dataclasses.asdict(stored_axis.metadata),
        "dtype":
        stored_axis.values.dtype,
        "edges":
        _get_edge_list(stored_axis),
        "value_names":
        _get_value_names_at(
            stored_axis,
            indices=_match_values.get_matching_indices(
                axis_name=axis.name,
                axis_values=stored_axis.values,
                requested_values=axis.values,
                value_tolerance=value_tolerance,
            ),
        ),
    }
    given_settings = {
        **dataclasses.asdict(axis.metadata),
        "dtype": axis.values.dtype,
        "edges": _get_edge_list(axis),
        "value_names": axis.value_names,
    }
    layout_rules.ensure_settings_match(
        subject=f"axis `{axis.name}`",
        stored_settings=stored_settings,
        given_settings=given_settings,
    )


def _get_edge_list(
    axis: axis_types.Axis,
) -> list[float] | None:
    if axis.edges is None:
        edge_list = None
    else:
        edge_list = axis.edges.tolist()
    return edge_list


def _get_value_names_at(
    axis: axis_types.Axis,
    *,
    indices: numpy.typing.NDArray[numpy.intp],
) -> tuple[str, ...] | None:
    if axis.value_names is None:
        value_names = None
    else:
        value_names = tuple(axis.value_names[_index] for _index in indices.tolist())
    return value_names


def load_axis(
    file_path: pathlib.Path,
    *,
    axis_name: str,
) -> axis_types.Axis:
    """Return an axis with its values, in the dtype stored on disk, and its metadata."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        axis = _read_layout.read_axis(
            h5_file,
            axis_name=axis_name,
        )
    return axis


def get_axis_names(
    file_path: pathlib.Path,
) -> list[str]:
    """Return the names of every axis in the file."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        axis_names = _read_layout.get_axis_names(h5_file)
    return axis_names


##
## === EXTEND
##


def extend_axis(
    file_path: pathlib.Path,
    *,
    axis_name: str,
    new_values: numpy.typing.NDArray[typing.Any],
    new_value_names: tuple[str, ...] | None = None,
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> None:
    """
    Add new values to an axis; every dataset on the axis grows with it, and its new entries start as gaps.

    Values the axis already stores, within `value_tolerance`, are skipped, so a writer can extend the axis before
    every fill. Values past the end of the axis only resize the datasets. Values inside its range shift existing
    entries, which rewrites each dataset on the axis. An axis that carries `value_names` needs one name per given
    value, and a value it already stores must keep its name; an axis that carries `edges` cannot be extended.
    """
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        axis = _read_layout.read_axis(
            h5_file,
            axis_name=axis_name,
        )
        cast_values = _as_axis_dtype_values(
            axis=axis,
            values=new_values,
        )
        _ensure_value_names_fit(
            axis=axis,
            values=cast_values,
            value_names=new_value_names,
        )
        values_to_add, value_names_to_add = _drop_stored_values(
            axis=axis,
            values=cast_values,
            value_names=new_value_names,
            value_tolerance=value_tolerance,
        )
        values_are_new = values_to_add.size > 0
        if values_are_new:
            _add_new_axis_values(
                h5_file,
                axis=axis,
                new_values=values_to_add,
                new_value_names=value_names_to_add,
            )


def _as_axis_dtype_values(
    *,
    axis: axis_types.Axis,
    values: numpy.typing.NDArray[typing.Any],
) -> numpy.typing.NDArray[typing.Any]:
    values = numpy.asarray(values)
    cast_values = values.astype(axis.values.dtype)
    values_survive_cast = bool(
        numpy.array_equal(
            cast_values,
            values,
        ),
    )
    if not values_survive_cast:
        raise ValueError(
            f"new values of axis `{axis.name}` change when stored as `{axis.values.dtype}`, the axis dtype.",
        )
    layout_rules.ensure_valid_axis_values(
        cast_values,
        axis_name=axis.name,
    )
    return cast_values


def _ensure_value_names_fit(
    *,
    axis: axis_types.Axis,
    values: numpy.typing.NDArray[typing.Any],
    value_names: tuple[str, ...] | None,
) -> None:
    axis_has_value_names = axis.value_names is not None
    value_names_are_given = value_names is not None
    if axis_has_value_names != value_names_are_given:
        raise ValueError(
            f"`new_value_names` must be given exactly when axis `{axis.name}` carries value names.",
        )
    if (value_names is not None) and (len(value_names) != values.size):
        raise ValueError(
            f"`new_value_names` must hold one name per new value ({values.size}); got {len(value_names)}.",
        )


def _drop_stored_values(
    *,
    axis: axis_types.Axis,
    values: numpy.typing.NDArray[typing.Any],
    value_names: tuple[str, ...] | None,
    value_tolerance: axis_types.ValueTolerance,
) -> tuple[numpy.typing.NDArray[typing.Any], tuple[str, ...] | None]:
    value_is_stored = _match_values.get_stored_mask(
        axis_name=axis.name,
        axis_values=axis.values,
        requested_values=values,
        value_tolerance=value_tolerance,
    )
    if (axis.value_names is not None) and (value_names is not None):
        stored_indices = _match_values.get_matching_indices(
            axis_name=axis.name,
            axis_values=axis.values,
            requested_values=values[value_is_stored],
            value_tolerance=value_tolerance,
        )
        _ensure_stored_values_keep_their_names(
            axis_name=axis.name,
            stored_values=values[value_is_stored],
            stored_value_names=tuple(axis.value_names[_index] for _index in stored_indices.tolist()),
            given_value_names=_select_names(
                value_names=value_names,
                selection_mask=value_is_stored,
            ),
        )
        kept_value_names = _select_names(
            value_names=value_names,
            selection_mask=~value_is_stored,
        )
    else:
        kept_value_names = None
    kept_values = values[~value_is_stored]
    return kept_values, kept_value_names


def _select_names(
    *,
    value_names: tuple[str, ...],
    selection_mask: numpy.typing.NDArray[numpy.bool_],
) -> tuple[str, ...]:
    selected_names = tuple(
        _value_name for _value_name, _is_selected in zip(value_names, selection_mask.tolist()) if _is_selected
    )
    return selected_names


def _ensure_stored_values_keep_their_names(
    *,
    axis_name: str,
    stored_values: numpy.typing.NDArray[typing.Any],
    stored_value_names: tuple[str, ...],
    given_value_names: tuple[str, ...],
) -> None:
    renamed_values = [
        _value for _value, _stored_name, _given_name in
        zip(stored_values.tolist(), stored_value_names, given_value_names) if _stored_name != _given_name
    ]
    values_are_renamed = len(renamed_values) > 0
    if values_are_renamed:
        raise ValueError(
            f"axis `{axis_name}` already stores {renamed_values} under other names; a stored value keeps its name.",
        )


def _add_new_axis_values(
    h5_file: h5py.File,
    *,
    axis: axis_types.Axis,
    new_values: numpy.typing.NDArray[typing.Any],
    new_value_names: tuple[str, ...] | None,
) -> None:
    merged_axis = _create_merged_axis(
        axis=axis,
        new_values=new_values,
        new_value_names=new_value_names,
    )
    if axis.values.size == 0:
        values_are_appended = True
    else:
        values_are_appended = bool(new_values[0] > axis.values[-1])
    if values_are_appended:
        _append_axis_values(
            h5_file,
            merged_axis=merged_axis,
        )
    else:
        _insert_axis_values(
            h5_file,
            axis=axis,
            merged_axis=merged_axis,
        )


def _create_merged_axis(
    *,
    axis: axis_types.Axis,
    new_values: numpy.typing.NDArray[typing.Any],
    new_value_names: tuple[str, ...] | None,
) -> axis_types.Axis:
    if axis.edges is not None:
        raise ValueError(
            f"axis `{axis.name}` carries `edges`, so it cannot be extended; build a new axis instead.",
        )
    merged_values = numpy.union1d(axis.values, new_values)
    if (axis.value_names is not None) and (new_value_names is not None):
        merged_value_names = _merge_value_names(
            merged_values=merged_values,
            old_values=axis.values,
            old_value_names=axis.value_names,
            new_values=new_values,
            new_value_names=new_value_names,
        )
    else:
        merged_value_names = None
    merged_axis = axis_types.Axis(
        name=axis.name,
        values=merged_values,
        metadata=axis.metadata,
        value_names=merged_value_names,
    )
    return merged_axis


def _merge_value_names(
    *,
    merged_values: numpy.typing.NDArray[typing.Any],
    old_values: numpy.typing.NDArray[typing.Any],
    old_value_names: tuple[str, ...],
    new_values: numpy.typing.NDArray[typing.Any],
    new_value_names: tuple[str, ...],
) -> tuple[str, ...]:
    value_name_lookup = dict(
        zip(
            old_values.tolist(),
            old_value_names,
        ),
    ) | dict(
        zip(
            new_values.tolist(),
            new_value_names,
        ),
    )
    merged_value_names = tuple(value_name_lookup[_value] for _value in merged_values.tolist())
    return merged_value_names


def _append_axis_values(
    h5_file: h5py.File,
    *,
    merged_axis: axis_types.Axis,
) -> None:
    _write_axis(
        h5_file,
        axis=merged_axis,
    )
    for dataset_name in _read_layout.get_dataset_names_using_axis(
            h5_file,
            axis_name=merged_axis.name,
    ):
        _grow_dataset_along_axis(
            h5_dataset=_read_layout.get_h5_dataset(
                h5_file,
                dataset_name=dataset_name,
            ),
            axis=merged_axis,
        )


def _grow_dataset_along_axis(
    *,
    h5_dataset: h5py.Dataset,
    axis: axis_types.Axis,
) -> None:
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    grown_shape = list(h5_dataset.shape)
    for dimension_index, dimension_axis_name in enumerate(axis_names):
        if dimension_axis_name == axis.name:
            grown_shape[dimension_index] = axis.values.size
    h5_dataset.resize(tuple(grown_shape))


def _insert_axis_values(
    h5_file: h5py.File,
    *,
    axis: axis_types.Axis,
    merged_axis: axis_types.Axis,
) -> None:
    old_positions = numpy.searchsorted(merged_axis.values, axis.values)
    _write_axis(
        h5_file,
        axis=merged_axis,
    )
    for dataset_name in _read_layout.get_dataset_names_using_axis(
            h5_file,
            axis_name=axis.name,
    ):
        h5_dataset = _read_layout.get_h5_dataset(
            h5_file,
            dataset_name=dataset_name,
        )
        old_dataset_values = _read_layout.read_values(h5_dataset)
        dataset_axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
        new_dataset_values = _insert_gaps_into_dataset(
            old_dataset_values=old_dataset_values,
            dataset_axis_names=dataset_axis_names,
            extended_axis_name=axis.name,
            old_positions=old_positions,
            new_length=merged_axis.values.size,
        )
        _write_layout.rebuild_h5_dataset(
            h5_file,
            dataset_name=dataset_name,
            values=new_dataset_values,
        )


def _insert_gaps_into_dataset(
    *,
    old_dataset_values: numpy.typing.NDArray[typing.Any],
    dataset_axis_names: tuple[str, ...],
    extended_axis_name: str,
    old_positions: numpy.typing.NDArray[numpy.intp],
    new_length: int,
) -> numpy.typing.NDArray[typing.Any]:
    new_shape = list(old_dataset_values.shape)
    index_arrays: list[numpy.typing.NDArray[numpy.intp]] = []
    for dimension_index, dimension_axis_name in enumerate(dataset_axis_names):
        if dimension_axis_name == extended_axis_name:
            new_shape[dimension_index] = new_length
            index_arrays.append(old_positions)
        else:
            index_arrays.append(numpy.arange(old_dataset_values.shape[dimension_index]))
    new_dataset_values = numpy.full(
        tuple(new_shape),
        numpy.nan,
        dtype=old_dataset_values.dtype,
    )
    new_dataset_values[numpy.ix_(*index_arrays)] = old_dataset_values
    return new_dataset_values


def _write_axis(
    h5_file: h5py.File,
    *,
    axis: axis_types.Axis,
) -> None:
    h5_axis = _read_layout.get_h5_axis(
        h5_file,
        axis_name=axis.name,
    )
    _write_layout.write_axis_values(
        h5_axis,
        values=axis.values,
    )
    if axis.value_names is not None:
        h5_axis.attrs[layout_rules.AttributeNames.VALUE_NAMES.value] = list(axis.value_names)


##
## === REMOVE
##


def remove_axis(
    file_path: pathlib.Path,
    *,
    axis_name: str,
) -> None:
    """Remove an axis that no dataset uses; its disk space is only reclaimed by repacking the file."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        _read_layout.get_h5_axis(
            h5_file,
            axis_name=axis_name,
        )
        dataset_names = _read_layout.get_dataset_names_using_axis(
            h5_file,
            axis_name=axis_name,
        )
        if len(dataset_names) > 0:
            raise ValueError(
                f"axis `{axis_name}` is still used by {dataset_names}; remove those datasets first.",
            )
        del h5_file[axis_name]


def remove_axis_values(
    file_path: pathlib.Path,
    *,
    axis_name: str,
    values: numpy.typing.NDArray[typing.Any],
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> None:
    """
    Remove entries from an axis; every dataset on the axis loses the same entries and is rewritten.

    Each of `values` must match a stored value within `value_tolerance`.
    """
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        axis = _read_layout.read_axis(
            h5_file,
            axis_name=axis_name,
        )
        kept_mask = _get_kept_mask(
            axis=axis,
            values=numpy.atleast_1d(numpy.asarray(values)),
            value_tolerance=value_tolerance,
        )
        kept_axis = _create_kept_axis(
            axis=axis,
            kept_mask=kept_mask,
        )
        _write_axis(
            h5_file,
            axis=kept_axis,
        )
        for dataset_name in _read_layout.get_dataset_names_using_axis(
                h5_file,
                axis_name=axis_name,
        ):
            _remove_entries_from_dataset(
                h5_file,
                dataset_name=dataset_name,
                axis_name=axis_name,
                kept_mask=kept_mask,
            )


def _get_kept_mask(
    *,
    axis: axis_types.Axis,
    values: numpy.typing.NDArray[typing.Any],
    value_tolerance: axis_types.ValueTolerance,
) -> numpy.typing.NDArray[numpy.bool_]:
    removed_indices = _match_values.get_matching_indices(
        axis_name=axis.name,
        axis_values=axis.values,
        requested_values=values,
        value_tolerance=value_tolerance,
    )
    kept_mask = numpy.ones(axis.values.size, dtype=bool)
    kept_mask[removed_indices] = False
    values_are_kept = bool(numpy.any(kept_mask))
    if not values_are_kept:
        raise ValueError(
            f"removing every value of axis `{axis.name}` would leave it empty; use `remove_axis` instead.",
        )
    return kept_mask


def _create_kept_axis(
    *,
    axis: axis_types.Axis,
    kept_mask: numpy.typing.NDArray[numpy.bool_],
) -> axis_types.Axis:
    if axis.edges is not None:
        raise ValueError(
            f"axis `{axis.name}` carries `edges`, so its values cannot be removed; build a new axis.",
        )
    if axis.value_names is not None:
        kept_value_names = tuple(
            _value_name for _value_name, _is_kept in zip(axis.value_names, kept_mask.tolist()) if _is_kept
        )
    else:
        kept_value_names = None
    kept_axis = axis_types.Axis(
        name=axis.name,
        values=axis.values[kept_mask],
        metadata=axis.metadata,
        value_names=kept_value_names,
    )
    return kept_axis


def _remove_entries_from_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
    axis_name: str,
    kept_mask: numpy.typing.NDArray[numpy.bool_],
) -> None:
    h5_dataset = _read_layout.get_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    kept_dataset_values = _read_layout.read_values(h5_dataset)
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    for dimension_index, dimension_axis_name in enumerate(axis_names):
        if dimension_axis_name == axis_name:
            kept_dataset_values = numpy.compress(
                kept_mask,
                kept_dataset_values,
                axis=dimension_index,
            )
    _write_layout.rebuild_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
        values=kept_dataset_values,
    )


## } MODULE
