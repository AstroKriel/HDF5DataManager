## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import typing

## third-party
import h5py
import numpy
import numpy.typing

## local
from bifrost import _read_layout, axis_types, layout_rules, metadata_types

##
## === METADATA
##


def write_metadata(
    h5_object: h5py.HLObject,
    *,
    metadata: metadata_types.Metadata,
) -> None:
    """Write each field of `metadata` as an attribute of the same name; a field left as `None` is not written."""
    for attribute_name, attribute_value in dataclasses.asdict(metadata).items():
        if attribute_value is not None:
            h5_object.attrs[attribute_name] = attribute_value


##
## === RESIZABLE
##


def _create_resizable_h5_dataset(
    h5_file: h5py.File,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: numpy.dtype[typing.Any],
    fill_value: float | None,
) -> h5py.Dataset:
    ## h5py guesses chunk shapes from the shape at creation, so a dimension of length zero is created with length one
    ## and then shrunk; its chunks match those of a dataset created with its first entry
    creation_shape = tuple(max(_length, 1) for _length in shape)
    h5_dataset = h5_file.create_dataset(
        name,
        shape=creation_shape,
        maxshape=tuple(None for _ in shape),
        chunks=True,
        dtype=dtype,
        fillvalue=fill_value,
    )
    h5_dataset.resize(shape)
    return h5_dataset


##
## === AXES
##


def create_h5_axis(
    h5_file: h5py.File,
    *,
    axis: axis_types.Axis,
) -> h5py.Dataset:
    """Write `axis` at the root as a resizable dimension scale, with its metadata."""
    h5_axis = _create_resizable_h5_dataset(
        h5_file,
        name=axis.name,
        shape=axis.values.shape,
        dtype=axis.values.dtype,
        fill_value=None,
    )
    h5_axis[:] = axis.values
    h5_axis.make_scale(axis.name)
    write_metadata(
        h5_axis,
        metadata=axis.metadata,
    )
    if axis.edges is not None:
        h5_axis.attrs[layout_rules.AttributeNames.EDGES.value] = axis.edges
    if axis.value_names is not None:
        h5_axis.attrs[layout_rules.AttributeNames.VALUE_NAMES.value] = list(axis.value_names)
    return h5_axis


def write_axis_values(
    h5_axis: h5py.Dataset,
    *,
    values: numpy.typing.NDArray[typing.Any],
) -> None:
    """Resize `h5_axis` to `values` and write them in full."""
    h5_axis.resize((values.size, ))
    h5_axis[:] = values


##
## === DATASETS
##


def create_h5_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
    axis_names: tuple[str, ...],
    shape: tuple[int, ...],
    dtype: numpy.dtype[typing.Any],
) -> h5py.Dataset:
    """Create a resizable dataset filled with NaN, and attach each of its dimensions to its axis."""
    h5_dataset = _create_resizable_h5_dataset(
        h5_file,
        name=dataset_name,
        shape=shape,
        dtype=dtype,
        fill_value=numpy.nan,
    )
    for dimension_index, axis_name in enumerate(axis_names):
        h5_axis = _read_layout.get_h5_axis(
            h5_file,
            axis_name=axis_name,
        )
        h5_dataset.dims[dimension_index].attach_scale(h5_axis)
    return h5_dataset


def write_values_by_chunk(
    h5_dataset: h5py.Dataset,
    *,
    values: numpy.typing.NDArray[typing.Any],
) -> None:
    """Write `values` chunk by chunk, skipping chunks that hold only NaN, so gaps stay unstored."""
    for chunk_slices in _read_layout.get_chunk_slices(h5_dataset):
        write_block_unless_gaps(
            h5_dataset,
            slices=chunk_slices,
            values=values[chunk_slices],
        )


def write_block_unless_gaps(
    h5_dataset: h5py.Dataset,
    *,
    slices: tuple[slice, ...],
    values: numpy.typing.NDArray[typing.Any],
) -> None:
    """Write `values` into `slices` of `h5_dataset`, unless they are all NaN, so gaps stay unstored."""
    values_hold_data = bool(numpy.any(~numpy.isnan(values)))
    if values_hold_data:
        h5_dataset[slices] = values


def rebuild_h5_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
    values: numpy.typing.NDArray[typing.Any],
) -> None:
    """Replace `dataset_name` with a new dataset holding `values`, keeping its axes and metadata."""
    h5_dataset = _read_layout.get_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    metadata = _read_layout.read_metadata(h5_dataset)
    dtype = h5_dataset.dtype
    delete_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    new_h5_dataset = create_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
        axis_names=axis_names,
        shape=values.shape,
        dtype=dtype,
    )
    write_metadata(
        new_h5_dataset,
        metadata=metadata,
    )
    write_values_by_chunk(
        new_h5_dataset,
        values=values,
    )


def delete_h5_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
) -> None:
    """Detach `dataset_name` from its axes, delete it, then delete any groups it leaves empty."""
    h5_dataset = _read_layout.get_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    for dimension_index, axis_name in enumerate(axis_names):
        h5_axis = _read_layout.get_h5_axis(
            h5_file,
            axis_name=axis_name,
        )
        h5_dataset.dims[dimension_index].detach_scale(h5_axis)
    del h5_file[dataset_name]
    _delete_empty_parent_groups(
        h5_file,
        dataset_name=dataset_name,
    )


def _delete_empty_parent_groups(
    h5_file: h5py.File,
    *,
    dataset_name: str,
) -> None:
    name_parts = dataset_name.split("/")
    group_names = ["/".join(name_parts[:_num_parts]) for _num_parts in range(len(name_parts) - 1, 0, -1)]
    for group_name in group_names:
        h5_group = h5_file[group_name]
        group_is_empty = isinstance(h5_group, h5py.Group) and (len(h5_group) == 0)
        if group_is_empty:
            del h5_file[group_name]


## } MODULE
