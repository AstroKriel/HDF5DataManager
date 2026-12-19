## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import collections.abc
import dataclasses
import typing

## third-party
import h5py
import numpy
import numpy.typing

## local
from bifrost import _match_values, _read_layout, axis_types

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class EntrySelection:
    """
    The entries of a dataset chosen along its axes: for each dimension, the indices it covers.

    Fields
    ---
    - `axes`:
        The full axis of each dimension, in dimension order.

    - `index_arrays`:
        One increasing array of indices per dimension, in dimension order; a dimension not named covers its whole
        axis.

    - `dimension_is_dropped`:
        Per dimension, `True` iff it was chosen by a single value, so the values for it carry no such dimension.
    """

    axes: tuple[axis_types.Axis, ...]
    index_arrays: tuple[numpy.typing.NDArray[numpy.intp], ...]
    dimension_is_dropped: tuple[bool, ...]

    @property
    def values_shape(
        self,
    ) -> tuple[int, ...]:
        """The shape the values for this selection have."""
        values_shape = tuple(
            _index_array.size
            for _index_array, _is_dropped in zip(self.index_arrays, self.dimension_is_dropped)
            if not _is_dropped
        )
        return values_shape

    @property
    def block_slices(
        self,
    ) -> tuple[slice, ...]:
        """The smallest block of the dataset that holds every selected entry."""
        block_slices = tuple(
            slice(
                _get_block_start(_index_array),
                _get_block_start(_index_array) + _get_block_length(_index_array),
            ) for _index_array in self.index_arrays
        )
        return block_slices

    @property
    def indices_in_block(
        self,
    ) -> tuple[numpy.typing.NDArray[numpy.intp], ...]:
        """The selected entries, as indices into the block from `block_slices`, ready for `numpy.ix_`."""
        indices_in_block = numpy.ix_(
            *(_index_array - _get_block_start(_index_array) for _index_array in self.index_arrays),
        )
        return indices_in_block


def _get_block_start(
    index_array: numpy.typing.NDArray[numpy.intp],
) -> int:
    if index_array.size == 0:
        block_start = 0
    else:
        block_start = int(index_array.min())
    return block_start


def _get_block_length(
    index_array: numpy.typing.NDArray[numpy.intp],
) -> int:
    if index_array.size == 0:
        block_length = 0
    else:
        block_length = int(index_array.max()) - int(index_array.min()) + 1
    return block_length


##
## === SELECT
##


def as_axis_values(
    axis_values: collections.abc.Mapping[str, typing.Any] | None,
) -> collections.abc.Mapping[str, typing.Any]:
    """Return `axis_values`, or an empty mapping for `None`, meaning no axis is chosen by value."""
    if axis_values is None:
        resolved_axis_values: collections.abc.Mapping[str, typing.Any] = {}
    else:
        resolved_axis_values = axis_values
    return resolved_axis_values


def as_axis_ranges(
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None,
) -> collections.abc.Mapping[str, axis_types.AxisRange]:
    """Return `axis_ranges`, or an empty mapping for `None`, meaning no axis is chosen by range."""
    if axis_ranges is None:
        resolved_axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] = {}
    else:
        resolved_axis_ranges = axis_ranges
    return resolved_axis_ranges


def select_entries(
    h5_file: h5py.File,
    *,
    h5_dataset: h5py.Dataset,
    axis_values: collections.abc.Mapping[str, typing.Any],
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange],
    value_tolerance: axis_types.ValueTolerance,
) -> EntrySelection:
    """
    Choose the entries of `h5_dataset` along its axes.

    `axis_values` maps an axis of the dataset to a single value, which drops that dimension, or to an increasing 1D
    sequence of values; each must match a stored value within `value_tolerance`. `axis_ranges` maps an axis to an
    `AxisRange`. An axis named in neither is covered in full; an axis named in both is refused.
    """
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    _ensure_known_axis_names(
        dataset_name=str(h5_dataset.name).lstrip("/"),
        axis_names=axis_names,
        axis_values=axis_values,
        axis_ranges=axis_ranges,
    )
    axes = tuple(_read_layout.read_axis(
        h5_file,
        axis_name=_axis_name,
    ) for _axis_name in axis_names)
    index_arrays: list[numpy.typing.NDArray[numpy.intp]] = []
    dimension_is_dropped: list[bool] = []
    for axis in axes:
        if axis.name in axis_values:
            requested_values = numpy.asarray(axis_values[axis.name])
            index_arrays.append(
                _find_indices(
                    axis=axis,
                    requested_values=requested_values,
                    value_tolerance=value_tolerance,
                ),
            )
            dimension_is_dropped.append(requested_values.ndim == 0)
        elif axis.name in axis_ranges:
            range_slice = _match_values.get_range_slice(
                axis,
                axis_range=axis_ranges[axis.name],
                value_tolerance=value_tolerance,
            )
            index_arrays.append(
                numpy.arange(
                    range_slice.start,
                    range_slice.stop,
                ),
            )
            dimension_is_dropped.append(False)
        else:
            index_arrays.append(numpy.arange(axis.values.size))
            dimension_is_dropped.append(False)
    entry_selection = EntrySelection(
        axes=axes,
        index_arrays=tuple(index_arrays),
        dimension_is_dropped=tuple(dimension_is_dropped),
    )
    return entry_selection


def _ensure_known_axis_names(
    *,
    dataset_name: str,
    axis_names: tuple[str, ...],
    axis_values: collections.abc.Mapping[str, typing.Any],
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange],
) -> None:
    named_axis_names = list(axis_values) + list(axis_ranges)
    unknown_axis_names = [_axis_name for _axis_name in named_axis_names if _axis_name not in axis_names]
    if len(unknown_axis_names) > 0:
        raise KeyError(
            f"dataset `{dataset_name}` has no axes {unknown_axis_names}; its axes are {list(axis_names)}.",
        )
    doubly_named_axis_names = [_axis_name for _axis_name in axis_values if _axis_name in axis_ranges]
    if len(doubly_named_axis_names) > 0:
        raise ValueError(
            f"axes {doubly_named_axis_names} are chosen by both a value and a range; choose each axis one way.",
        )


def _find_indices(
    *,
    axis: axis_types.Axis,
    requested_values: numpy.typing.NDArray[typing.Any],
    value_tolerance: axis_types.ValueTolerance,
) -> numpy.typing.NDArray[numpy.intp]:
    requested_values_1d = numpy.atleast_1d(requested_values)
    if requested_values_1d.ndim != 1:
        raise ValueError(
            f"values chosen on axis `{axis.name}` must be a single value or 1D; got shape {requested_values.shape}.",
        )
    indices = _match_values.get_matching_indices(
        axis_name=axis.name,
        axis_values=axis.values,
        requested_values=requested_values_1d,
        value_tolerance=value_tolerance,
    )
    indices_are_increasing = bool(numpy.all(numpy.diff(indices) > 0))
    if not indices_are_increasing:
        raise ValueError(
            f"values chosen on axis `{axis.name}` must be increasing and match different stored values;"
            f" got {requested_values_1d.tolist()}.",
        )
    return indices


##
## === READ
##


def read_selected_values(
    h5_dataset: h5py.Dataset,
    *,
    entry_selection: EntrySelection,
) -> numpy.typing.NDArray[typing.Any]:
    """Read the selected entries of `h5_dataset`; only the block holding them is read from disk."""
    num_selected_entries = int(numpy.prod(entry_selection.values_shape))
    if num_selected_entries == 0:
        selected_values = numpy.empty(entry_selection.values_shape, dtype=h5_dataset.dtype)
    else:
        block_values = numpy.asarray(h5_dataset[entry_selection.block_slices])
        selected_values = block_values[entry_selection.indices_in_block].reshape(entry_selection.values_shape)
    return selected_values


def select_axis_entries(
    axis: axis_types.Axis,
    *,
    indices: numpy.typing.NDArray[numpy.intp],
) -> axis_types.Axis:
    """Return the entries of `axis` at `indices`; an axis with `edges` keeps them only for a contiguous run."""
    if axis.edges is None:
        selected_edges = None
    else:
        selected_edges = _select_edges(
            axis_name=axis.name,
            edges=axis.edges,
            indices=indices,
        )
    if axis.value_names is None:
        selected_value_names = None
    else:
        selected_value_names = tuple(axis.value_names[_index] for _index in indices.tolist())
    selected_axis = axis_types.Axis(
        name=axis.name,
        values=axis.values[indices],
        metadata=axis.metadata,
        edges=selected_edges,
        value_names=selected_value_names,
    )
    return selected_axis


def _select_edges(
    *,
    axis_name: str,
    edges: numpy.typing.NDArray[numpy.float64],
    indices: numpy.typing.NDArray[numpy.intp],
) -> numpy.typing.NDArray[numpy.float64] | None:
    indices_are_contiguous = bool(numpy.all(numpy.diff(indices) == 1))
    if not indices_are_contiguous:
        raise ValueError(
            f"axis `{axis_name}` carries `edges`, so only a contiguous run of its values can be chosen; use a range.",
        )
    ## an empty axis cannot carry edges
    if indices.size == 0:
        selected_edges = None
    else:
        selected_edges = edges[int(indices[0]):int(indices[-1]) + 2]
    return selected_edges


## } MODULE
