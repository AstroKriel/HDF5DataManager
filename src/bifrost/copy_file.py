## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import collections.abc
import dataclasses
import os
import pathlib
import shutil
import time

## third-party
import h5py
import numpy

## local
from bifrost import (
    _match_values,
    _read_layout,
    _select_entries,
    _write_layout,
    axis_types,
    inspect_file,
    layout_rules,
    manage_file,
)

##
## === CONSTANTS
##

## Lustre records write times to the second, so only a file unwritten for longer shows every later write
REPACK_UNWRITTEN_SECONDS: float = 2.0
REPACK_POLL_SECONDS: float = 0.1

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class RepackResult:
    """The size of a file before and after repacking."""

    old_size_bytes: int
    new_size_bytes: int


@dataclasses.dataclass(frozen=True)
class _FileState:
    """What changes when any process writes to or replaces a file, on any machine sharing its disk."""

    size_bytes: int
    modified_ns: int
    inode: int


##
## === EXTRACT
##


def extract_datasets(
    file_path: pathlib.Path,
    *,
    output_path: pathlib.Path,
    names: collections.abc.Sequence[str],
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange] | None = None,
    value_tolerance: axis_types.ValueTolerance = axis_types.DEFAULT_VALUE_TOLERANCE,
    chunk_sizing: layout_rules.ChunkSizing | None = None,
) -> None:
    """
    Write a new, standalone file holding only the chosen datasets and the axes they use.

    Each of `names` is a dataset or a group, which brings every dataset below it. `axis_ranges` trims the named axes,
    and every chosen dataset on them, to the entries inside each range, whose ends match the stored values within
    `value_tolerance`. The new file is chunked for its own shapes with `chunk_sizing`, or with the chunk target of the
    source file when it is `None`. The new file is written next to `output_path` and only moved into place once
    complete; an existing file at `output_path` is refused.
    """
    file_path = pathlib.Path(file_path)
    output_path = pathlib.Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"a file already exists at {output_path}; remove it first, or pick another path.",
        )
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        dataset_names = _resolve_dataset_names(
            h5_file,
            names=names,
        )
        axis_names = _get_axis_names_of_datasets(
            h5_file,
            dataset_names=dataset_names,
        )
        partial_path = _write_partial_copy(
            h5_file,
            output_path=output_path,
            axis_names=axis_names,
            dataset_names=dataset_names,
            axis_ranges=_select_entries.as_axis_ranges(axis_ranges),
            value_tolerance=value_tolerance,
            chunk_sizing=chunk_sizing,
        )
    os.replace(partial_path, output_path)


def _resolve_dataset_names(
    h5_file: h5py.File,
    *,
    names: collections.abc.Sequence[str],
) -> list[str]:
    if len(names) == 0:
        raise ValueError("`names` must name at least one dataset or group.")
    all_dataset_names = _read_layout.get_dataset_names(h5_file)
    dataset_names: list[str] = []
    for name in names:
        if name in all_dataset_names:
            dataset_names.append(name)
        else:
            dataset_names.extend(
                _read_layout.get_dataset_names_in_group(
                    h5_file,
                    group_name=name,
                ),
            )
    unique_dataset_names = sorted(set(dataset_names))
    return unique_dataset_names


def _get_axis_names_of_datasets(
    h5_file: h5py.File,
    *,
    dataset_names: list[str],
) -> list[str]:
    axis_names = {
        _axis_name
        for _dataset_name in dataset_names
        for _axis_name in _read_layout.get_dataset_axis_names(
            _read_layout.get_h5_dataset(
                h5_file,
                dataset_name=_dataset_name,
            ),
        )
    }
    sorted_axis_names = sorted(axis_names)
    return sorted_axis_names


##
## === REPACK
##


def repack_file(
    file_path: pathlib.Path,
    *,
    chunk_sizing: layout_rules.ChunkSizing | None = None,
) -> RepackResult:
    """
    Rewrite a file to reclaim the space left inside it by removed data, and re-chunk it for its current shapes.

    `chunk_sizing` replaces the chunk target of the file; `None` keeps it. The copy is written next to the file and
    replaces it only once complete, so a failure leaves the original untouched. Refuses to start when the disk has
    less free space than the copy needs. Since a process on another machine sharing the disk can write without HDF5
    locking it out, it first waits until the file has gone `REPACK_UNWRITTEN_SECONDS` unwritten, and discards the copy
    if the file changed while it was copied.
    """
    file_path = pathlib.Path(file_path)
    _wait_until_unwritten(file_path)
    with manage_file.open_bifrost_file(
            file_path,
            file_mode=manage_file.FileModes.READ,
    ) as h5_file:
        old_file_state = _get_file_state(file_path)
        file_was_written_meanwhile = _get_seconds_since_written(old_file_state) < REPACK_UNWRITTEN_SECONDS
        if file_was_written_meanwhile:
            raise RuntimeError(
                f"{file_path} was written while repacking waited to open it; a job may still be writing to it.",
            )
        partial_path = _write_partial_copy(
            h5_file,
            output_path=file_path,
            axis_names=_read_layout.get_axis_names(h5_file),
            dataset_names=_read_layout.get_dataset_names(h5_file),
            axis_ranges={},
            value_tolerance=axis_types.DEFAULT_VALUE_TOLERANCE,
            chunk_sizing=chunk_sizing,
        )
        file_is_unchanged = _get_file_state(file_path) == old_file_state
        if not file_is_unchanged:
            partial_path.unlink()
            raise RuntimeError(
                f"{file_path} changed while it was being repacked, so the copy was discarded; a job may still be"
                " writing to it.",
            )
        ## replaced while still open, so no process on this machine can write in between
        os.replace(partial_path, file_path)
    repack_result = RepackResult(
        old_size_bytes=old_file_state.size_bytes,
        new_size_bytes=file_path.stat().st_size,
    )
    return repack_result


def _get_file_state(
    file_path: pathlib.Path,
) -> _FileState:
    file_stat = file_path.stat()
    file_state = _FileState(
        size_bytes=file_stat.st_size,
        modified_ns=file_stat.st_mtime_ns,
        inode=file_stat.st_ino,
    )
    return file_state


def _get_seconds_since_written(
    file_state: _FileState,
) -> float:
    seconds_since_written = time.time() - file_state.modified_ns / 1e9
    return seconds_since_written


def _wait_until_unwritten(
    file_path: pathlib.Path,
) -> None:
    wait_deadline = time.monotonic() + manage_file.LOCK_WAIT_SECONDS
    while _get_seconds_since_written(_get_file_state(file_path)) < REPACK_UNWRITTEN_SECONDS:
        wait_is_over = time.monotonic() > wait_deadline
        if wait_is_over:
            raise RuntimeError(
                f"{file_path} was written within every {REPACK_UNWRITTEN_SECONDS:.0f} s for"
                f" {manage_file.LOCK_WAIT_SECONDS:.0f} s; a job may still be writing to it, so repack it once the job"
                " is done.",
            )
        time.sleep(REPACK_POLL_SECONDS)


##
## === COPY
##


def get_partial_path(
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Return where a copy is written before it is moved into place at `output_path`."""
    partial_path = output_path.with_name(f"{output_path.name}.partial")
    return partial_path


def ensure_enough_free_space(
    *,
    directory: pathlib.Path,
    needed_bytes: int,
) -> None:
    """Raise unless the disk holding `directory` has at least `needed_bytes` free."""
    free_bytes = shutil.disk_usage(directory).free
    if free_bytes < needed_bytes:
        raise OSError(
            f"the copy needs about {needed_bytes} bytes, but the disk holding {directory} has {free_bytes} free.",
        )


def _get_copied_slice(
    axis: axis_types.Axis,
    *,
    axis_range: axis_types.AxisRange | None,
    value_tolerance: axis_types.ValueTolerance,
) -> slice:
    if axis_range is None:
        copied_slice = slice(0, axis.values.size)
    else:
        copied_slice = _match_values.get_range_slice(
            axis,
            axis_range=axis_range,
            value_tolerance=value_tolerance,
        )
    return copied_slice


def _write_partial_copy(
    h5_file: h5py.File,
    *,
    output_path: pathlib.Path,
    axis_names: list[str],
    dataset_names: list[str],
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange],
    value_tolerance: axis_types.ValueTolerance,
    chunk_sizing: layout_rules.ChunkSizing | None,
) -> pathlib.Path:
    """Write the copy next to `output_path` and return its path; a failure removes the partial copy."""
    ensure_enough_free_space(
        directory=output_path.parent,
        needed_bytes=inspect_file.get_member_stored_bytes(
            h5_file,
            member_names=axis_names + dataset_names,
        ),
    )
    partial_path = get_partial_path(output_path)
    try:
        with h5py.File(partial_path, "w-") as new_h5_file:
            _copy_file_contents(
                h5_file,
                new_h5_file=new_h5_file,
                axis_names=axis_names,
                dataset_names=dataset_names,
                axis_ranges=axis_ranges,
                value_tolerance=value_tolerance,
                chunk_sizing=chunk_sizing,
            )
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    return partial_path


def _copy_file_contents(
    h5_file: h5py.File,
    *,
    new_h5_file: h5py.File,
    axis_names: list[str],
    dataset_names: list[str],
    axis_ranges: collections.abc.Mapping[str, axis_types.AxisRange],
    value_tolerance: axis_types.ValueTolerance,
    chunk_sizing: layout_rules.ChunkSizing | None,
) -> None:
    for attribute_name, attribute_value in h5_file.attrs.items():
        new_h5_file.attrs[attribute_name] = attribute_value
    if chunk_sizing is not None:
        manage_file.write_chunk_sizing(
            new_h5_file,
            chunk_sizing=chunk_sizing,
        )
    range_slices: dict[str, slice] = {}
    for axis_name in axis_names:
        axis = _read_layout.read_axis(
            h5_file,
            axis_name=axis_name,
        )
        range_slices[axis_name] = _get_copied_slice(
            axis,
            axis_range=axis_ranges.get(axis_name),
            value_tolerance=value_tolerance,
        )
        _write_layout.create_h5_axis(
            new_h5_file,
            axis=_select_entries.select_axis_entries(
                axis,
                indices=numpy.arange(range_slices[axis_name].start, range_slices[axis_name].stop),
            ),
        )
    for dataset_name in dataset_names:
        _copy_dataset(
            h5_dataset=_read_layout.get_h5_dataset(
                h5_file,
                dataset_name=dataset_name,
            ),
            new_h5_file=new_h5_file,
            dataset_name=dataset_name,
            range_slices=range_slices,
        )


def _copy_dataset(
    *,
    h5_dataset: h5py.Dataset,
    new_h5_file: h5py.File,
    dataset_name: str,
    range_slices: dict[str, slice],
) -> None:
    axis_names = _read_layout.get_dataset_axis_names(h5_dataset)
    dataset_slices = tuple(range_slices[_axis_name] for _axis_name in axis_names)
    new_h5_dataset = _write_layout.create_h5_dataset(
        new_h5_file,
        dataset_name=dataset_name,
        axis_names=axis_names,
        shape=tuple(_slice.stop - _slice.start for _slice in dataset_slices),
        dtype=h5_dataset.dtype,
    )
    _write_layout.write_metadata(
        new_h5_dataset,
        metadata=_read_layout.read_metadata(h5_dataset),
    )
    for chunk_slices in _read_layout.get_chunk_slices(h5_dataset):
        _copy_chunk(
            h5_dataset=h5_dataset,
            new_h5_dataset=new_h5_dataset,
            chunk_slices=chunk_slices,
            dataset_slices=dataset_slices,
        )


def _copy_chunk(
    *,
    h5_dataset: h5py.Dataset,
    new_h5_dataset: h5py.Dataset,
    chunk_slices: tuple[slice, ...],
    dataset_slices: tuple[slice, ...],
) -> None:
    overlap_slices = _find_overlap_slices(
        chunk_slices=chunk_slices,
        dataset_slices=dataset_slices,
    )
    if overlap_slices is not None:
        source_slices, target_slices = overlap_slices
        _write_layout.write_block_unless_gaps(
            new_h5_dataset,
            slices=target_slices,
            values=h5_dataset[source_slices],
        )


def _find_overlap_slices(
    *,
    chunk_slices: tuple[slice, ...],
    dataset_slices: tuple[slice, ...],
) -> tuple[tuple[slice, ...], tuple[slice, ...]] | None:
    """Where a chunk overlaps the copied part: as slices of the source, and of the copy; `None` if it does not."""
    source_slices: list[slice] = []
    target_slices: list[slice] = []
    for chunk_slice, dataset_slice in zip(chunk_slices, dataset_slices):
        overlap_start = max(chunk_slice.start, dataset_slice.start)
        overlap_stop = min(chunk_slice.stop, dataset_slice.stop)
        source_slices.append(
            slice(
                overlap_start,
                overlap_stop,
            ),
        )
        target_slices.append(
            slice(
                overlap_start - dataset_slice.start,
                overlap_stop - dataset_slice.start,
            ),
        )
    chunk_overlaps = all(_slice.stop > _slice.start for _slice in source_slices)
    if chunk_overlaps:
        overlap_slices = (tuple(source_slices), tuple(target_slices))
    else:
        overlap_slices = None
    return overlap_slices


## } MODULE
