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
from bifrost import _read_layout

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class EntrySelection:
    """
    The entries of a dataset chosen by exact axis values: for each dimension, the indices it covers.

    Fields
    ---
    - `index_arrays`:
        One array of indices per dimension, in dimension order; a dimension not named covers its whole axis.

    - `dimension_is_dropped`:
        Per dimension, `True` iff it was chosen by a single value, so the values for it carry no such dimension.
    """

    index_arrays: tuple[numpy.typing.NDArray[numpy.intp], ...]
    dimension_is_dropped: tuple[bool, ...]

    @property
    def values_shape(
        self,
    ) -> tuple[int, ...]:
        """The shape the values for this selection must have."""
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
                int(_index_array.min()),
                int(_index_array.max()) + 1,
            ) for _index_array in self.index_arrays
        )
        return block_slices

    @property
    def indices_in_block(
        self,
    ) -> tuple[numpy.typing.NDArray[numpy.intp], ...]:
        """The selected entries, as indices into the block from `block_slices`, ready for `numpy.ix_`."""
        indices_in_block = numpy.ix_(
            *(_index_array - _index_array.min() for _index_array in self.index_arrays),
        )
        return indices_in_block


##
## === SELECT
##


def select_entries(
    h5_file: h5py.File,
    *,
    h5_dataset: h5py.Dataset,
    axis_values: collections.abc.Mapping[str, typing.Any],
) -> EntrySelection:
    """
    Choose the entries of `h5_dataset` at exact values of its axes.

    Each name in `axis_values` is one of the axes of the dataset, mapped to a single value, which drops that dimension,
    or to a 1D sequence of values. Every value must be held by its axis.
    """
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    unknown_axis_names = [_axis_name for _axis_name in axis_values if _axis_name not in axis_names]
    if len(unknown_axis_names) > 0:
        raise KeyError(
            f"dataset `{h5_dataset.name}` has no axes {unknown_axis_names}; its axes are {list(axis_names)}.",
        )
    index_arrays: list[numpy.typing.NDArray[numpy.intp]] = []
    dimension_is_dropped: list[bool] = []
    for axis_name in axis_names:
        axis_coordinates = _read_layout.read_values(
            _read_layout.get_h5_axis(
                h5_file,
                axis_name=axis_name,
            ),
        )
        if axis_name in axis_values:
            requested_values = numpy.asarray(axis_values[axis_name])
            index_arrays.append(
                _find_indices(
                    axis_name=axis_name,
                    axis_coordinates=axis_coordinates,
                    requested_values=requested_values,
                ),
            )
            dimension_is_dropped.append(requested_values.ndim == 0)
        else:
            index_arrays.append(numpy.arange(axis_coordinates.size))
            dimension_is_dropped.append(False)
    entry_selection = EntrySelection(
        index_arrays=tuple(index_arrays),
        dimension_is_dropped=tuple(dimension_is_dropped),
    )
    return entry_selection


def _find_indices(
    *,
    axis_name: str,
    axis_coordinates: numpy.typing.NDArray[typing.Any],
    requested_values: numpy.typing.NDArray[typing.Any],
) -> numpy.typing.NDArray[numpy.intp]:
    requested_values_1d = numpy.atleast_1d(requested_values)
    if requested_values_1d.ndim != 1:
        raise ValueError(
            f"values chosen on axis `{axis_name}` must be a single value or 1D; got shape {requested_values.shape}.",
        )
    num_unique_values = numpy.unique(requested_values_1d).size
    if num_unique_values != requested_values_1d.size:
        raise ValueError(
            f"values chosen on axis `{axis_name}` must not repeat; got {requested_values_1d.tolist()}.",
        )
    missing_values = numpy.setdiff1d(requested_values_1d, axis_coordinates)
    if missing_values.size > 0:
        raise ValueError(
            f"axis `{axis_name}` does not hold {missing_values.tolist()}; extend the axis first.",
        )
    indices = numpy.searchsorted(axis_coordinates, requested_values_1d)
    return indices


## } MODULE
