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
from bifrost import axis_types, layout_rules, metadata_types

##
## === CHUNKS
##


def read_chunk_sizing(
    h5_file: h5py.File,
) -> layout_rules.ChunkSizing:
    """Return the `ChunkSizing` recorded on the file, which every new axis and dataset in it follows."""
    chunk_sizing = layout_rules.ChunkSizing(
        target_bytes=int(
            numpy.asarray(h5_file.attrs[layout_rules.AttributeNames.CHUNK_TARGET_BYTES.value]),
        ),
    )
    return chunk_sizing


def get_chunk_shape(
    h5_dataset: h5py.Dataset,
) -> tuple[int, ...]:
    """Return the chunk shape of an axis or dataset, which bifrost always stores in chunks."""
    chunk_shape = h5_dataset.chunks
    if chunk_shape is None:
        raise ValueError(
            f"`{h5_dataset.name}` is not chunked; bifrost stores every axis and dataset in chunks.",
        )
    return tuple(int(_length) for _length in chunk_shape)


##
## === FIND OBJECTS
##


def get_axis_names(
    h5_file: h5py.File,
) -> list[str]:
    """Return the names of the axes, which are the dimension scales at the root."""
    axis_names = [
        _member_name for _member_name, _member in h5_file.items()
        if isinstance(_member, h5py.Dataset) and _member.is_scale
    ]
    return sorted(axis_names)


def get_dataset_names(
    h5_file: h5py.File,
) -> list[str]:
    """Return the full names of the datasets, in every group, leaving out the axes."""
    dataset_names: list[str] = []

    def _record_dataset_name(
        member_name: str,
        member: typing.Any,
    ) -> None:
        member_is_dataset = isinstance(member, h5py.Dataset)
        if member_is_dataset and (not member.is_scale):
            dataset_names.append(member_name)

    h5_file.visititems(_record_dataset_name)
    sorted_dataset_names = sorted(dataset_names)
    return sorted_dataset_names


def get_h5_axis(
    h5_file: h5py.File,
    *,
    axis_name: str,
) -> h5py.Dataset:
    """Return the HDF5 dataset that holds `axis_name`."""
    h5_member = h5_file.get(axis_name)
    member_is_axis = isinstance(h5_member, h5py.Dataset) and h5_member.is_scale
    if not member_is_axis:
        raise KeyError(f"axis not found: `{axis_name}`; the file holds {get_axis_names(h5_file)}.")
    h5_axis = as_h5_dataset(h5_member)
    return h5_axis


def get_h5_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
) -> h5py.Dataset:
    """Return the HDF5 dataset that holds `dataset_name`."""
    h5_member = h5_file.get(dataset_name)
    member_is_dataset = isinstance(h5_member, h5py.Dataset) and (not h5_member.is_scale)
    if not member_is_dataset:
        raise KeyError(f"dataset not found: `{dataset_name}`; the file holds {get_dataset_names(h5_file)}.")
    h5_dataset = as_h5_dataset(h5_member)
    return h5_dataset


def as_h5_dataset(
    h5_member: object,
) -> h5py.Dataset:
    """Return `h5_member` typed as an HDF5 dataset, after checking that it is one."""
    if not isinstance(h5_member, h5py.Dataset):
        raise TypeError(f"expected an HDF5 dataset; got `{type(h5_member).__name__}`.")
    return h5_member


def read_values(
    h5_dataset: h5py.Dataset,
) -> numpy.typing.NDArray[typing.Any]:
    """Return every value of `h5_dataset`, in the dtype stored on disk."""
    values = numpy.asarray(h5_dataset[()])
    return values


def get_chunk_slices(
    h5_dataset: h5py.Dataset,
) -> list[tuple[slice, ...]]:
    """Return the slices of every chunk of `h5_dataset`; none for a dataset without entries, which h5py cannot iterate."""
    if h5_dataset.size == 0:
        chunk_slices: list[tuple[slice, ...]] = []
    else:
        chunk_slices = list(h5_dataset.iter_chunks())
    return chunk_slices


def get_dataset_names_in_group(
    h5_file: h5py.File,
    *,
    group_name: str,
) -> list[str]:
    """Return the full names of the datasets in `group_name` and the groups below it."""
    group_prefix = f"{group_name}/"
    dataset_names = [
        _dataset_name for _dataset_name in get_dataset_names(h5_file)
        if _dataset_name.startswith(group_prefix)
    ]
    if len(dataset_names) == 0:
        raise KeyError(f"group not found, or holds no datasets: `{group_name}`.")
    return dataset_names


##
## === READ LINKS
##


def get_dataset_axis_names(
    h5_dataset: h5py.Dataset,
) -> tuple[str, ...]:
    """Return the name of the axis attached to each dimension of `h5_dataset`, in dimension order."""
    axis_names = tuple(str(_dimension[0].name).lstrip("/") for _dimension in h5_dataset.dims)
    return axis_names


def get_dataset_names_using_axis(
    h5_file: h5py.File,
    *,
    axis_name: str,
) -> list[str]:
    """Return the names of the datasets with a dimension attached to `axis_name`."""
    dataset_names = [
        _dataset_name for _dataset_name in get_dataset_names(h5_file) if axis_name in get_dataset_axis_names(
            get_h5_dataset(
                h5_file,
                dataset_name=_dataset_name,
            ),
        )
    ]
    return dataset_names


##
## === READ METADATA
##


def read_metadata(
    h5_object: h5py.HLObject,
) -> metadata_types.Metadata:
    """Return the `Metadata` that `h5_object` carries, reading each field from the attribute of the same name."""
    metadata_fields = dataclasses.fields(metadata_types.Metadata)
    attribute_values = {
        _field.name: str(h5_object.attrs[_field.name])
        for _field in metadata_fields
        if _field.name in h5_object.attrs
    }
    missing_attribute_names = [
        _field.name
        for _field in metadata_fields
        if (_field.default is dataclasses.MISSING) and (_field.name not in attribute_values)
    ]
    if len(missing_attribute_names) > 0:
        raise ValueError(f"`{h5_object.name}` is missing its required attributes {missing_attribute_names}.")
    metadata = metadata_types.Metadata(**attribute_values)
    return metadata


def read_axis(
    h5_file: h5py.File,
    *,
    axis_name: str,
) -> axis_types.Axis:
    """Return `axis_name` with its values, in the dtype stored on disk, and its metadata."""
    h5_axis = get_h5_axis(
        h5_file,
        axis_name=axis_name,
    )
    edges_attribute_name = layout_rules.AttributeNames.EDGES.value
    value_names_attribute_name = layout_rules.AttributeNames.VALUE_NAMES.value
    edges_are_present = edges_attribute_name in h5_axis.attrs
    if edges_are_present:
        edges = numpy.asarray(h5_axis.attrs[edges_attribute_name])
    else:
        edges = None
    value_names_are_present = value_names_attribute_name in h5_axis.attrs
    if value_names_are_present:
        value_names = tuple(
            str(_value_name) for _value_name in numpy.asarray(h5_axis.attrs[value_names_attribute_name])
        )
    else:
        value_names = None
    axis = axis_types.Axis(
        name=axis_name,
        values=read_values(h5_axis),
        metadata=read_metadata(h5_axis),
        edges=edges,
        value_names=value_names,
    )
    return axis


## } MODULE
