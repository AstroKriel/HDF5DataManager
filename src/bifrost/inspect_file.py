## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import math
import pathlib
import typing

## third-party
import h5py
import numpy
import numpy.typing

## local
from bifrost import (
    _read_layout,
    manage_file,
    metadata_types,
)

##
## === CONSTANTS
##

## unused space below both is mostly HDF5 bookkeeping, which repacking does not reclaim
REPACK_MINIMUM_UNUSED_BYTES: int = 1024 * 1024
REPACK_MINIMUM_UNUSED_FRACTION: float = 0.1

## chunks are small once many of them each hold under this share of the chunk target, as for a dataset whose first
## axis was short when it was created and has grown since; a small table stored as one chunk never counts
SMALL_CHUNK_MAXIMUM_FRACTION: float = 0.25
SMALL_CHUNK_MINIMUM_COUNT: int = 16

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class AxisSummary:
    """
    An axis at a glance: how long it is, the range it spans, and its units.

    Fields
    ---
    - `minimum`, `maximum`:
        `None` when the axis is empty.

    - `value_names`:
        The names of its values, for an axis that stands for text.
    """

    name: str
    length: int
    minimum: float | None
    maximum: float | None
    units: str
    value_names: tuple[str, ...] | None


@dataclasses.dataclass(frozen=True)
class DatasetSummary:
    """A dataset at a glance: its shape in named axes, its units, and how many of its entries are filled."""

    name: str
    axis_names: tuple[str, ...]
    shape: tuple[int, ...]
    units: str
    num_entries: int
    num_filled_entries: int
    chunk_shape: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class FileSummary:
    """
    A whole file at a glance.

    Fields
    ---
    - `unused_bytes`:
        The file size less the bytes its axes and datasets take up: space left by removed data, which repacking
        reclaims, plus HDF5 bookkeeping, which it does not.

    - `names_with_small_chunks`:
        The axes and datasets stored in many chunks well below the chunk target of the file; repacking re-chunks them
        for their current shapes.
    """

    file_path: pathlib.Path
    file_size_bytes: int
    unused_bytes: int
    file_attributes: dict[str, str]
    axis_summaries: tuple[AxisSummary, ...]
    dataset_summaries: tuple[DatasetSummary, ...]
    names_with_small_chunks: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class AxisCoverage:
    """Along one axis of a dataset: how many entries are filled, and the axis ranges that are gaps."""

    axis_name: str
    length: int
    num_filled_entries: int
    gap_ranges: tuple[tuple[float, float], ...]


@dataclasses.dataclass(frozen=True)
class DatasetDetail:
    """
    One dataset in detail: its metadata, a summary of its values, and its coverage along each axis.

    Fields
    ---
    - `minimum`, `maximum`, `mean`, `median`:
        Over the filled entries; `None` when every entry is a gap.
    """

    dataset_summary: DatasetSummary
    metadata: metadata_types.Metadata
    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None
    axis_coverages: tuple[AxisCoverage, ...]


##
## === WHOLE FILE
##


def get_file_summary(
    file_path: pathlib.Path,
) -> FileSummary:
    """Summarise a whole file: its size and unused space, its attributes, its axes, and its datasets."""
    file_path = pathlib.Path(file_path)
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        file_attributes = {
            _attribute_name: str(_attribute_value)
            for _attribute_name, _attribute_value in h5_file.attrs.items()
        }
        axis_summaries = tuple(
            _summarise_axis(
                h5_file,
                axis_name=_axis_name,
            ) for _axis_name in _read_layout.get_axis_names(h5_file)
        )
        dataset_summaries = tuple(
            _summarise_dataset(
                h5_file,
                dataset_name=_dataset_name,
            ) for _dataset_name in _read_layout.get_dataset_names(h5_file)
        )
        stored_bytes = get_stored_bytes(h5_file)
        names_with_small_chunks = _find_names_with_small_chunks(h5_file)
    file_size_bytes = file_path.stat().st_size
    file_summary = FileSummary(
        file_path=file_path,
        file_size_bytes=file_size_bytes,
        unused_bytes=max(file_size_bytes - stored_bytes, 0),
        file_attributes=file_attributes,
        axis_summaries=axis_summaries,
        dataset_summaries=dataset_summaries,
        names_with_small_chunks=names_with_small_chunks,
    )
    return file_summary


def _find_names_with_small_chunks(
    h5_file: h5py.File,
) -> tuple[str, ...]:
    small_chunk_bytes = SMALL_CHUNK_MAXIMUM_FRACTION * _read_layout.read_chunk_sizing(h5_file).target_bytes
    member_names = _read_layout.get_axis_names(h5_file) + _read_layout.get_dataset_names(h5_file)
    names_with_small_chunks: list[str] = []
    for member_name in member_names:
        h5_member = _read_layout.as_h5_dataset(h5_file[member_name])
        chunk_bytes = math.prod(_read_layout.get_chunk_shape(h5_member)) * h5_member.dtype.itemsize
        chunks_are_small = chunk_bytes < small_chunk_bytes
        chunks_are_many = int(h5_member.id.get_num_chunks()) > SMALL_CHUNK_MINIMUM_COUNT
        if chunks_are_small and chunks_are_many:
            names_with_small_chunks.append(member_name)
    return tuple(names_with_small_chunks)


def check_repack_is_worthwhile(
    file_summary: FileSummary,
) -> bool:
    """Return whether the unused space is large enough, in bytes and as a share of the file, to be worth repacking."""
    unused_fraction = file_summary.unused_bytes / file_summary.file_size_bytes
    bytes_are_enough = file_summary.unused_bytes >= REPACK_MINIMUM_UNUSED_BYTES
    fraction_is_enough = unused_fraction >= REPACK_MINIMUM_UNUSED_FRACTION
    repack_is_worthwhile = bytes_are_enough and fraction_is_enough
    return repack_is_worthwhile


def get_stored_bytes(
    h5_file: h5py.File,
) -> int:
    """Return the bytes every axis and dataset of an open file takes up on disk, leaving out unwritten gaps."""
    member_names = _read_layout.get_axis_names(h5_file) + _read_layout.get_dataset_names(h5_file)
    stored_bytes = get_member_stored_bytes(
        h5_file,
        member_names=member_names,
    )
    return stored_bytes


def get_member_stored_bytes(
    h5_file: h5py.File,
    *,
    member_names: list[str],
) -> int:
    """Return the bytes the named axes and datasets of an open file take up on disk."""
    stored_bytes = sum(
        int(_read_layout.as_h5_dataset(h5_file[_member_name]).id.get_storage_size())
        for _member_name in member_names
    )
    return stored_bytes


def _summarise_axis(
    h5_file: h5py.File,
    *,
    axis_name: str,
) -> AxisSummary:
    axis = _read_layout.read_axis(
        h5_file,
        axis_name=axis_name,
    )
    if axis.values.size == 0:
        minimum = None
        maximum = None
    else:
        minimum = float(axis.values[0])
        maximum = float(axis.values[-1])
    axis_summary = AxisSummary(
        name=axis.name,
        length=int(axis.values.size),
        minimum=minimum,
        maximum=maximum,
        units=axis.metadata.units,
        value_names=axis.value_names,
    )
    return axis_summary


def _summarise_dataset(
    h5_file: h5py.File,
    *,
    dataset_name: str,
) -> DatasetSummary:
    h5_dataset = _read_layout.get_h5_dataset(
        h5_file,
        dataset_name=dataset_name,
    )
    dataset_summary = DatasetSummary(
        name=dataset_name,
        axis_names=_read_layout.get_dataset_axis_names(h5_dataset),
        shape=tuple(int(_length) for _length in h5_dataset.shape),
        units=_read_layout.read_metadata(h5_dataset).units,
        num_entries=int(numpy.prod(h5_dataset.shape)),
        num_filled_entries=_count_filled_entries(h5_dataset),
        chunk_shape=_read_layout.get_chunk_shape(h5_dataset),
    )
    return dataset_summary


def _count_filled_entries(
    h5_dataset: h5py.Dataset,
) -> int:
    num_filled_entries = sum(
        int(numpy.count_nonzero(~numpy.isnan(h5_dataset[_chunk_slices])))
        for _chunk_slices in _read_layout.get_chunk_slices(h5_dataset)
    )
    return num_filled_entries


##
## === ONE DATASET
##


def get_dataset_detail(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
) -> DatasetDetail:
    """Describe one dataset: its metadata, a summary of its values, and which entries along each axis are filled."""
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        dataset_summary = _summarise_dataset(
            h5_file,
            dataset_name=dataset_name,
        )
        h5_dataset = _read_layout.get_h5_dataset(
            h5_file,
            dataset_name=dataset_name,
        )
        values = _read_layout.read_values(h5_dataset)
        axis_coverages = tuple(
            _get_axis_coverage(
                values=values,
                dimension_index=_dimension_index,
                axis_name=_axis_name,
                axis_values=_read_layout.read_values(
                    _read_layout.get_h5_axis(
                        h5_file,
                        axis_name=_axis_name,
                    ),
                ),
            ) for _dimension_index, _axis_name in enumerate(dataset_summary.axis_names)
        )
        metadata = _read_layout.read_metadata(h5_dataset)
    value_summary = _summarise_values(values)
    dataset_detail = DatasetDetail(
        dataset_summary=dataset_summary,
        metadata=metadata,
        minimum=value_summary["minimum"],
        maximum=value_summary["maximum"],
        mean=value_summary["mean"],
        median=value_summary["median"],
        axis_coverages=axis_coverages,
    )
    return dataset_detail


def _summarise_values(
    values: numpy.typing.NDArray[typing.Any],
) -> dict[str, float | None]:
    filled_values = values[~numpy.isnan(values)]
    if filled_values.size == 0:
        value_summary: dict[str, float | None] = {
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
        }
    else:
        value_summary = {
            "minimum": float(numpy.min(filled_values)),
            "maximum": float(numpy.max(filled_values)),
            "mean": float(numpy.mean(filled_values)),
            "median": float(numpy.median(filled_values)),
        }
    return value_summary


def _get_axis_coverage(
    *,
    values: numpy.typing.NDArray[typing.Any],
    dimension_index: int,
    axis_name: str,
    axis_values: numpy.typing.NDArray[typing.Any],
) -> AxisCoverage:
    other_dimensions = tuple(_index for _index in range(values.ndim) if _index != dimension_index)
    entry_is_filled = numpy.any(
        ~numpy.isnan(values),
        axis=other_dimensions,
    )
    axis_coverage = AxisCoverage(
        axis_name=axis_name,
        length=int(axis_values.size),
        num_filled_entries=int(numpy.count_nonzero(entry_is_filled)),
        gap_ranges=_find_gap_ranges(
            entry_is_filled=entry_is_filled,
            axis_values=axis_values,
        ),
    )
    return axis_coverage


def _find_gap_ranges(
    *,
    entry_is_filled: numpy.typing.NDArray[numpy.bool_],
    axis_values: numpy.typing.NDArray[typing.Any],
) -> tuple[tuple[float, float], ...]:
    gap_ranges: list[tuple[float, float]] = []
    range_start_index: int | None = None
    for entry_index, is_filled in enumerate(entry_is_filled.tolist()):
        if (not is_filled) and (range_start_index is None):
            range_start_index = entry_index
        elif is_filled and (range_start_index is not None):
            gap_ranges.append((float(axis_values[range_start_index]), float(axis_values[entry_index - 1])))
            range_start_index = None
    if range_start_index is not None:
        gap_ranges.append((float(axis_values[range_start_index]), float(axis_values[-1])))
    return tuple(gap_ranges)


## } MODULE
