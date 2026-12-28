## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import collections.abc
import dataclasses
import pathlib
import typing

## third-party
import h5py
import numpy
import numpy.typing

## personal (remote)
from heimdall import validate_types

## local
from bifrost import (
    _read_layout,
    _select_entries,
    _write_layout,
    axis_types,
    layout_rules,
    manage_file,
    metadata_types,
)

##
## === ADD
##


def add_dataset(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
    axis_names: tuple[str, ...],
    metadata: metadata_types.Metadata,
    dtype: type[numpy.floating[typing.Any]] = numpy.float64,
) -> None:
    """
    Add a new dataset on existing axes, with every entry a gap until values are filled in.

    `dataset_name` may include groups (`<group>/<name>`); each of `axis_names` is the axis of one dimension, in order.
    Adding a dataset that already exists with the same settings does nothing, so a writer can add it before every
    fill; different settings, or a name used by an axis or group, are refused.
    """
    layout_rules.ensure_valid_dataset_name(dataset_name)
    _ensure_valid_axis_names(
        dataset_name=dataset_name,
        axis_names=axis_names,
    )
    validate_types.ensure_type(
        param=metadata,
        param_name=f"{dataset_name}.metadata",
        valid_types=metadata_types.Metadata,
    )
    dataset_dtype = numpy.dtype(dtype)
    layout_rules.ensure_valid_dataset_dtype(
        dataset_dtype,
        dataset_name=dataset_name,
    )
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        member = h5_file.get(dataset_name)
        dataset_is_present = isinstance(member, h5py.Dataset) and (not member.is_scale)
        if dataset_is_present:
            _ensure_dataset_matches(
                h5_dataset=_read_layout.get_h5_dataset(
                    h5_file,
                    dataset_name=dataset_name,
                ),
                dataset_name=dataset_name,
                axis_names=tuple(axis_names),
                metadata=metadata,
                dtype=dataset_dtype,
            )
        else:
            _create_dataset(
                h5_file,
                dataset_name=dataset_name,
                axis_names=axis_names,
                metadata=metadata,
                dtype=dataset_dtype,
            )


def _ensure_dataset_matches(
    *,
    h5_dataset: h5py.Dataset,
    dataset_name: str,
    axis_names: tuple[str, ...],
    metadata: metadata_types.Metadata,
    dtype: numpy.dtype[typing.Any],
) -> None:
    stored_settings = {
        "axis_names": _read_layout.get_dataset_axis_names(h5_dataset),
        **dataclasses.asdict(_read_layout.read_metadata(h5_dataset)),
        "dtype": h5_dataset.dtype,
    }
    given_settings = {
        "axis_names": axis_names,
        **dataclasses.asdict(metadata),
        "dtype": dtype,
    }
    layout_rules.ensure_settings_match(
        subject=f"dataset `{dataset_name}`",
        stored_settings=stored_settings,
        given_settings=given_settings,
    )


def _create_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
    axis_names: tuple[str, ...],
    metadata: metadata_types.Metadata,
    dtype: numpy.dtype[typing.Any],
) -> None:
    _ensure_name_is_available(
        h5_file,
        dataset_name=dataset_name,
    )
    shape = tuple(
        int(
            _read_layout.get_h5_axis(
                h5_file,
                axis_name=_axis_name,
            ).shape[0],
        ) for _axis_name in axis_names
    )
    h5_dataset = _write_layout.create_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
        axis_names=axis_names,
        shape=shape,
        dtype=dtype,
    )
    _write_layout.write_metadata(
        h5_dataset,
        metadata=metadata,
    )


def _ensure_valid_axis_names(
    *,
    dataset_name: str,
    axis_names: tuple[str, ...],
) -> None:
    if len(axis_names) == 0:
        raise ValueError(f"dataset `{dataset_name}` needs at least one axis.")
    num_unique_axis_names = len(set(axis_names))
    if num_unique_axis_names != len(axis_names):
        raise ValueError(f"dataset `{dataset_name}` names an axis more than once; got {list(axis_names)}.")


def _ensure_name_is_available(
    h5_file: h5py.File,
    *,
    dataset_name: str,
) -> None:
    name_parts = dataset_name.split("/")
    for num_parts in range(1, len(name_parts) + 1):
        partial_name = "/".join(name_parts[:num_parts])
        member = h5_file.get(partial_name)
        member_is_used = member is not None
        member_is_dataset = isinstance(member, h5py.Dataset)
        name_is_full = num_parts == len(name_parts)
        if (member_is_used and name_is_full) or member_is_dataset:
            raise ValueError(
                f"the name `{partial_name}` is already used in the file; remove it first, or pick another name.",
            )


def get_dataset_names(
    file_path: pathlib.Path,
) -> list[str]:
    """Return the full names of every dataset in the file, leaving out the axes."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        dataset_names = _read_layout.get_dataset_names(h5_file)
    return dataset_names


##
## === FILL AND CLEAR
##


def fill_values(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
    values: numpy.typing.NDArray[typing.Any],
    axis_values: collections.abc.Mapping[str, typing.Any] | None = None,
    overwrite: bool = False,
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> None:
    """
    Write values into a dataset at existing axis entries; values are stored in the dtype of the dataset.

    `axis_values` maps an axis of the dataset to a single value (which drops that dimension from `values`) or to an
    increasing 1D sequence of values, each matching a stored value within `value_tolerance`; axes not named are
    covered in full. Entries that are already filled are only replaced with `overwrite=True`.
    """
    values = numpy.asarray(values)
    layout_rules.ensure_finite_values(
        values,
        dataset_name=dataset_name,
    )
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        h5_dataset = _read_layout.get_h5_dataset(
            h5_file,
            dataset_name=dataset_name,
        )
        entry_selection = _select_entries.select_entries(
            h5_file,
            h5_dataset=h5_dataset,
            axis_values=_select_entries.as_axis_values(axis_values),
            axis_ranges={},
            value_tolerance=value_tolerance,
        )
        _ensure_values_fit_selection(
            dataset_name=dataset_name,
            values=values,
            entry_selection=entry_selection,
            dataset_axis_names=_read_layout.get_dataset_axis_names(h5_dataset),
        )
        _write_selected_entries(
            h5_dataset=h5_dataset,
            entry_selection=entry_selection,
            values=values,
            overwrite=overwrite,
        )


def _ensure_values_fit_selection(
    *,
    dataset_name: str,
    values: numpy.typing.NDArray[typing.Any],
    entry_selection: _select_entries.EntrySelection,
    dataset_axis_names: tuple[str, ...],
) -> None:
    selected_axis_names = [
        _axis_name
        for _axis_name, _is_dropped in zip(dataset_axis_names, entry_selection.dimension_is_dropped)
        if not _is_dropped
    ]
    expected_shape = entry_selection.values_shape
    every_axis_is_dropped = len(expected_shape) == 0
    if (values.ndim != 0) and every_axis_is_dropped:
        raise ValueError(
            f"values for dataset `{dataset_name}` must be a single value (shape ()), since every axis is chosen by"
            f" one value; got shape {values.shape}.",
        )
    if values.ndim != len(expected_shape):
        raise ValueError(
            f"values for dataset `{dataset_name}` must have one dimension per axis {selected_axis_names};"
            f" got shape {values.shape}.",
        )
    mismatch_descriptions = [
        f"{_num_given} entries along axis `{_axis_name}`, where {_num_expected} are selected"
        for _axis_name, _num_given, _num_expected in zip(selected_axis_names, values.shape, expected_shape)
        if _num_given != _num_expected
    ]
    if len(mismatch_descriptions) > 0:
        mismatch_text = "; ".join(mismatch_descriptions)
        raise ValueError(
            f"values for dataset `{dataset_name}` have {mismatch_text}; a change in length along an axis usually means"
            " the analysis settings changed, so check them, and only call `extend_axis` if the change is intended.",
        )


def _write_selected_entries(
    *,
    h5_dataset: h5py.Dataset,
    entry_selection: _select_entries.EntrySelection,
    values: numpy.typing.NDArray[typing.Any],
    overwrite: bool,
) -> None:
    block_values = h5_dataset[entry_selection.block_slices]
    selected_values = block_values[entry_selection.indices_in_block]
    entry_is_filled = ~numpy.isnan(selected_values)
    entries_are_filled = bool(numpy.any(entry_is_filled))
    if entries_are_filled and (not overwrite):
        raise ValueError(
            f"dataset `{str(h5_dataset.name).lstrip('/')}` is already filled at"
            f" {_describe_filled_entries(entry_selection=entry_selection, entry_is_filled=entry_is_filled,)};"
            " pass `overwrite=True` to replace the filled entries.",
        )
    block_values[entry_selection.indices_in_block] = values.reshape(selected_values.shape)
    h5_dataset[entry_selection.block_slices] = block_values


def _describe_filled_entries(
    *,
    entry_selection: _select_entries.EntrySelection,
    entry_is_filled: numpy.typing.NDArray[numpy.bool_],
) -> str:
    ## an axis whose every value is filled adds nothing, so a filled spectrum is named by its time alone
    axis_descriptions: list[str] = []
    for dimension_index, (axis, index_array) in enumerate(zip(
            entry_selection.axes,
            entry_selection.index_arrays,
    ), ):
        other_dimensions = tuple(
            _dimension_index for _dimension_index in range(entry_is_filled.ndim)
            if _dimension_index != dimension_index
        )
        index_is_filled = numpy.any(entry_is_filled, axis=other_dimensions)
        filled_indices = index_array[index_is_filled]
        every_value_is_filled = filled_indices.size == axis.values.size
        if not every_value_is_filled:
            axis_descriptions.append(
                f"`{axis.name}` {_format_axis_values(axis=axis, indices=filled_indices,)}",
            )
    if len(axis_descriptions) == 0:
        description = "every chosen entry"
    else:
        description = " and ".join(axis_descriptions)
    return description


def _format_axis_values(
    *,
    axis: axis_types.Axis,
    indices: numpy.typing.NDArray[numpy.intp],
) -> str:
    if axis.value_names is None:
        shown_values = axis.values[indices].tolist()
    else:
        shown_values = [axis.value_names[_index] for _index in indices.tolist()]
    if len(shown_values) == 1:
        values_text = str(shown_values[0])
    else:
        values_text = str(shown_values)
    return values_text


def clear_values(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
    axis_values: collections.abc.Mapping[str, typing.Any],
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> None:
    """Turn the chosen entries of a dataset back into gaps; `axis_values` chooses them as in `fill_values`."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        h5_dataset = _read_layout.get_h5_dataset(
            h5_file,
            dataset_name=dataset_name,
        )
        entry_selection = _select_entries.select_entries(
            h5_file,
            h5_dataset=h5_dataset,
            axis_values=axis_values,
            axis_ranges={},
            value_tolerance=value_tolerance,
        )
        block_values = h5_dataset[entry_selection.block_slices]
        block_values[entry_selection.indices_in_block] = numpy.nan
        h5_dataset[entry_selection.block_slices] = block_values


##
## === REMOVE
##


def remove_dataset(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
) -> None:
    """Remove a dataset; its disk space is only reclaimed by repacking the file."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        _write_layout.delete_h5_dataset(
            h5_file,
            dataset_name=dataset_name,
        )


def remove_group(
    file_path: pathlib.Path,
    *,
    group_name: str,
) -> None:
    """Remove every dataset in a group and the groups below it; the disk space is only reclaimed by repacking."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.WRITE,
    ) as h5_file:
        dataset_names = _read_layout.get_dataset_names_in_group(
            h5_file,
            group_name=group_name,
        )
        for dataset_name in dataset_names:
            _write_layout.delete_h5_dataset(
                h5_file,
                dataset_name=dataset_name,
            )


## } MODULE
