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

## local
from bifrost import (
    _read_layout,
    axis_types,
    manage_file,
    metadata_types,
)

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class LoadedDataset:
    """
    A dataset read from a file, with the part of each axis it covers.

    Fields
    ---
    - `values`:
        In the dtype stored on disk; gaps are NaN.

    - `axes`:
        One axis per dimension of `values`, in dimension order, trimmed to the loaded range.
    """

    name: str
    values: numpy.typing.NDArray[typing.Any]
    axes: tuple[axis_types.Axis, ...]
    metadata: metadata_types.Metadata


##
## === LOAD
##


def load_dataset(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None = None,
) -> LoadedDataset:
    """Read a dataset, or the part of it inside `axis_ranges`; only that part is read from disk."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        loaded_dataset = _read_dataset(
            h5_file,
            dataset_name=dataset_name,
            axis_ranges=as_axis_ranges(axis_ranges),
        )
    return loaded_dataset


def load_group(
    file_path: pathlib.Path,
    *,
    group_name: str,
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None = None,
) -> dict[str, LoadedDataset]:
    """Read every dataset in a group and the groups below it, each as in `load_dataset`, keyed by full name."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        dataset_names = _read_layout.get_dataset_names_in_group(
            h5_file,
            group_name=group_name,
        )
        loaded_datasets = {
            _dataset_name:
            _read_dataset(
                h5_file,
                dataset_name=_dataset_name,
                axis_ranges=as_axis_ranges(axis_ranges),
            )
            for _dataset_name in dataset_names
        }
    return loaded_datasets


def as_axis_ranges(
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None,
) -> collections.abc.Mapping[str, axis_types.AxisRange]:
    """Return `axis_ranges`, or an empty mapping for `None`, meaning every axis in full."""
    if axis_ranges is None:
        resolved_axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] = {}
    else:
        resolved_axis_ranges = axis_ranges
    return resolved_axis_ranges


def _read_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange],
) -> LoadedDataset:
    h5_dataset = _read_layout.get_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    unknown_axis_names = [_axis_name for _axis_name in axis_ranges if _axis_name not in axis_names]
    if len(unknown_axis_names) > 0:
        raise KeyError(
            f"dataset `{dataset_name}` has no axes {unknown_axis_names}; its axes are {list(axis_names)}.",
        )
    axes = [_read_layout.read_axis(
        h5_file,
        axis_name=_axis_name,
    ) for _axis_name in axis_names]
    range_slices = tuple(get_range_slice(
        _axis,
        axis_range=axis_ranges.get(_axis.name),
    ) for _axis in axes)
    loaded_dataset = LoadedDataset(
        name=dataset_name,
        values=h5_dataset[range_slices],
        axes=tuple(
            trim_axis(
                _axis,
                range_slice=_range_slice,
            ) for _axis, _range_slice in zip(axes, range_slices)
        ),
        metadata=_read_layout.read_metadata(h5_dataset),
    )
    return loaded_dataset


##
## === AXIS RANGES
##


def get_range_slice(
    axis: axis_types.Axis,
    *,
    axis_range: axis_types.AxisRange | None,
) -> slice:
    """Return the slice of `axis` inside `axis_range`, both ends included; the whole axis when it is `None`."""
    if axis_range is None:
        range_slice = slice(0, axis.values.size)
    else:
        range_slice = _get_slice_inside_range(
            axis,
            axis_range=axis_range,
        )
    return range_slice


def _get_slice_inside_range(
    axis: axis_types.Axis,
    *,
    axis_range: axis_types.AxisRange,
) -> slice:
    start_index = int(
        numpy.searchsorted(
            axis.values,
            axis_range.minimum,
            side="left",
        ),
    )
    stop_index = int(
        numpy.searchsorted(
            axis.values,
            axis_range.maximum,
            side="right",
        ),
    )
    if axis.values.size == 0:
        raise ValueError(
            f"axis `{axis.name}` is empty, so it holds no values from {axis_range.minimum} to {axis_range.maximum}.",
        )
    if stop_index <= start_index:
        raise ValueError(
            f"axis `{axis.name}` holds no values from {axis_range.minimum} to {axis_range.maximum};"
            f" it spans {axis.values[0]} to {axis.values[-1]}.",
        )
    range_slice = slice(start_index, stop_index)
    return range_slice


def trim_axis(
    axis: axis_types.Axis,
    *,
    range_slice: slice,
) -> axis_types.Axis:
    """Return the part of `axis` inside `range_slice`, with its edges and value names trimmed to match."""
    if axis.edges is not None:
        trimmed_edges = axis.edges[range_slice.start:range_slice.stop + 1]
    else:
        trimmed_edges = None
    if axis.value_names is not None:
        trimmed_value_names = axis.value_names[range_slice]
    else:
        trimmed_value_names = None
    trimmed_axis = axis_types.Axis(
        name=axis.name,
        values=axis.values[range_slice],
        metadata=axis.metadata,
        edges=trimmed_edges,
        value_names=trimmed_value_names,
    )
    return trimmed_axis


## } MODULE
