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
    _select_entries,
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
        One axis per dimension of `values`, in dimension order, holding only the loaded entries; a dimension chosen
        by a single value has no axis, since `values` has no such dimension.
    """

    name: str
    values: numpy.typing.NDArray[typing.Any]
    axes: tuple[axis_types.Axis, ...]
    metadata: metadata_types.Metadata


@dataclasses.dataclass(frozen=True)
class LoadedGroup:
    """
    The datasets of a group read from a file, each as in `load_dataset`.

    Fields
    ---
    - `loaded_datasets`:
        Every dataset in the group and the groups below it, sorted by full name.
    """

    name: str
    loaded_datasets: tuple[LoadedDataset, ...]

    def get_dataset(
        self,
        dataset_name: str,
    ) -> LoadedDataset:
        """Return the dataset named `dataset_name` within the group, such as `bin_centers` for `<group>/bin_centers`."""
        full_dataset_name = f"{self.name}/{dataset_name}"
        matching_datasets = [
            _loaded_dataset for _loaded_dataset in self.loaded_datasets
            if _loaded_dataset.name == full_dataset_name
        ]
        if len(matching_datasets) == 0:
            dataset_names_in_group = [
                _loaded_dataset.name.removeprefix(f"{self.name}/") for _loaded_dataset in self.loaded_datasets
            ]
            raise KeyError(
                f"group `{self.name}` holds no dataset `{dataset_name}`; it holds {dataset_names_in_group}.",
            )
        (loaded_dataset, ) = matching_datasets
        return loaded_dataset


##
## === LOAD
##


def load_dataset(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
    axis_values: collections.abc.Mapping[str, typing.Any] | None = None,
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None = None,
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> LoadedDataset:
    """
    Read a dataset, or the part of it chosen along its axes; only that part is read from disk.

    `axis_values` chooses entries as in `fill_values`: a single value drops that dimension, and a 1D sequence keeps
    it. `axis_ranges` chooses a span of an axis, both ends included. Values and range ends match the stored values
    within `value_tolerance`.
    """
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        loaded_dataset = _read_dataset(
            h5_file,
            dataset_name=dataset_name,
            axis_values=_select_entries.as_axis_values(axis_values),
            axis_ranges=_select_entries.as_axis_ranges(axis_ranges),
            value_tolerance=value_tolerance,
        )
    return loaded_dataset


def load_group(
    file_path: pathlib.Path,
    *,
    group_name: str,
    axis_values: collections.abc.Mapping[str, typing.Any] | None = None,
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None = None,
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
) -> LoadedGroup:
    """Read every dataset in a group and the groups below it, each chosen along its axes as in `load_dataset`."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        dataset_names = _read_layout.get_dataset_names_in_group(
            h5_file,
            group_name=group_name,
        )
        loaded_datasets = tuple(
            _read_dataset(
                h5_file,
                dataset_name=_dataset_name,
                axis_values=_select_entries.as_axis_values(axis_values),
                axis_ranges=_select_entries.as_axis_ranges(axis_ranges),
                value_tolerance=value_tolerance,
            ) for _dataset_name in sorted(dataset_names)
        )
    loaded_group = LoadedGroup(
        name=group_name.strip("/"),
        loaded_datasets=loaded_datasets,
    )
    return loaded_group


def _read_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
    axis_values: collections.abc.Mapping[str, typing.Any],
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange],
    value_tolerance: axis_types.ValueTolerance,
) -> LoadedDataset:
    h5_dataset = _read_layout.get_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    entry_selection = _select_entries.select_entries(
        h5_file,
        h5_dataset=h5_dataset,
        axis_values=axis_values,
        axis_ranges=axis_ranges,
        value_tolerance=value_tolerance,
    )
    loaded_axes = tuple(
        _select_entries.select_axis_entries(
            _axis,
            indices=_index_array,
        )
        for _axis, _index_array, _is_dropped in
        zip(entry_selection.axes, entry_selection.index_arrays, entry_selection.dimension_is_dropped)
        if not _is_dropped
    )
    loaded_dataset = LoadedDataset(
        name=dataset_name,
        values=_select_entries.read_selected_values(
            h5_dataset,
            entry_selection=entry_selection,
        ),
        axes=loaded_axes,
        metadata=_read_layout.read_metadata(h5_dataset),
    )
    return loaded_dataset


## } MODULE
