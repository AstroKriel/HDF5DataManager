## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import collections.abc
import contextlib
import enum
import pathlib
import time

## third-party
import h5py
import numpy

## local
from bifrost import layout_rules

##
## === CONSTANTS
##

## long enough for another process to finish reading or writing a snapshot
LOCK_WAIT_SECONDS: float = 60.0
LOCK_RETRY_SECONDS: float = 0.01

##
## === DATA TYPES
##


class FileModes(str, enum.Enum):
    """How a bifrost file is opened: `READ` changes nothing; `WRITE` changes an existing file in place."""
    READ = "r"
    WRITE = "r+"


##
## === OPEN FILES
##


@contextlib.contextmanager
def open_bifrost_file(
    file_path: pathlib.Path,
    *,
    file_mode: FileModes,
) -> collections.abc.Generator[h5py.File]:
    """
    Open an existing bifrost file, after checking it has a layout version this package understands.

    While another process on the same machine has the file open, HDF5 refuses to open it for writing, and refuses
    to read it while it is being written; this waits up to `LOCK_WAIT_SECONDS` for the other process to close it.
    """
    file_path = pathlib.Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"bifrost file not found: {file_path}.")
    h5_file = _open_once_unlocked(
        file_path,
        file_mode=file_mode,
    )
    with h5_file:
        _ensure_known_layout_version(
            h5_file,
            file_path=file_path,
        )
        yield h5_file


def _open_once_unlocked(
    file_path: pathlib.Path,
    *,
    file_mode: FileModes,
) -> h5py.File:
    wait_deadline = time.monotonic() + LOCK_WAIT_SECONDS
    while True:
        try:
            h5_file = h5py.File(file_path, file_mode.value)
            return h5_file
        except BlockingIOError as error:
            wait_is_over = time.monotonic() > wait_deadline
            if wait_is_over:
                raise BlockingIOError(
                    f"another process has {file_path} open; waited {LOCK_WAIT_SECONDS:.0f} s for it to close.",
                ) from error
        time.sleep(LOCK_RETRY_SECONDS)


def _ensure_known_layout_version(
    h5_file: h5py.File,
    *,
    file_path: pathlib.Path,
) -> None:
    version_is_present = layout_rules.AttributeNames.LAYOUT_VERSION.value in h5_file.attrs
    if not version_is_present:
        raise ValueError(
            f"{file_path} is not a bifrost file: it has no `{layout_rules.AttributeNames.LAYOUT_VERSION.value}` attribute.",
        )
    layout_version = int(
        numpy.asarray(h5_file.attrs[layout_rules.AttributeNames.LAYOUT_VERSION.value]).item(),
    )
    if layout_version != layout_rules.LAYOUT_VERSION:
        raise ValueError(
            f"{file_path} uses bifrost layout {layout_version}; this package reads layout {layout_rules.LAYOUT_VERSION}.",
        )


##
## === CREATE FILES
##


def create_file(
    file_path: pathlib.Path,
    *,
    description: str | None = None,
    chunk_sizing: layout_rules.ChunkSizing = layout_rules.DEFAULT_CHUNK_SIZING,
) -> None:
    """
    Create an empty bifrost file; refuses to replace a file that already exists.

    Every axis and dataset added later is stored in chunks of about `chunk_sizing`; `copy_file.repack_file` changes it.
    """
    file_path = pathlib.Path(file_path)
    layout_rules.ensure_valid_description(description)
    if file_path.exists():
        raise FileExistsError(f"a file already exists at {file_path}; remove it first, or pick another path.")
    with h5py.File(file_path, "w-") as h5_file:
        h5_file.attrs[layout_rules.AttributeNames.LAYOUT_VERSION.value] = layout_rules.LAYOUT_VERSION
        write_chunk_sizing(
            h5_file,
            chunk_sizing=chunk_sizing,
        )
        if description is not None:
            h5_file.attrs[layout_rules.AttributeNames.FILE_DESCRIPTION.value] = description


def write_chunk_sizing(
    h5_file: h5py.File,
    *,
    chunk_sizing: layout_rules.ChunkSizing,
) -> None:
    """Record `chunk_sizing` on the file, for the axes and datasets created in it from now on."""
    h5_file.attrs[layout_rules.AttributeNames.CHUNK_TARGET_BYTES.value] = chunk_sizing.target_bytes


##
## === FILE ATTRIBUTES
##


def add_file_attributes(
    file_path: pathlib.Path,
    *,
    attributes: collections.abc.Mapping[str, int | float | str],
    overwrite: bool = False,
) -> None:
    """
    Store values that describe the whole file, such as simulation parameters or a parameter file as text.

    An attribute that already exists is only replaced with `overwrite=True`; the layout version and chunk target are
    never replaced here.
    """
    _ensure_valid_file_attributes(attributes)
    with open_bifrost_file(
            file_path,
            file_mode=FileModes.WRITE,
    ) as h5_file:
        existing_attribute_names = [
            _attribute_name for _attribute_name in attributes if _attribute_name in h5_file.attrs
        ]
        attributes_would_be_replaced = len(existing_attribute_names) > 0
        if attributes_would_be_replaced and (not overwrite):
            raise ValueError(
                f"the file already holds {existing_attribute_names}; pass `overwrite=True` to replace them.",
            )
        for attribute_name, attribute_value in attributes.items():
            h5_file.attrs[attribute_name] = attribute_value


def _ensure_valid_file_attributes(
    attributes: collections.abc.Mapping[str, int | float | str],
) -> None:
    for attribute_name, attribute_value in attributes.items():
        attribute_name_is_valid = layout_rules.check_name_part_is_valid(attribute_name)
        if not attribute_name_is_valid:
            raise ValueError(f"attribute names must be snake_case; got `{attribute_name}`.")
        if attribute_name == layout_rules.AttributeNames.LAYOUT_VERSION.value:
            raise ValueError(f"`{attribute_name}` is set when the file is created and cannot be replaced.")
        if attribute_name == layout_rules.AttributeNames.CHUNK_TARGET_BYTES.value:
            raise ValueError(f"`{attribute_name}` is set when the file is created, and changed by repacking.")
        value_is_bool = isinstance(attribute_value, bool)
        value_is_allowed = isinstance(attribute_value, (int, float, str)) and (not value_is_bool)
        if not value_is_allowed:
            raise TypeError(
                f"attribute `{attribute_name}` must be an int, float, or string; got `{type(attribute_value).__name__}`.",
            )


def load_file_attributes(
    file_path: pathlib.Path,
) -> dict[str, int | float | str]:
    """Return every attribute of the whole file, including the layout version."""
    with open_bifrost_file(
            file_path,
            file_mode=FileModes.READ,
    ) as h5_file:
        file_attributes = {
            _attribute_name: _as_python_value(_attribute_value)
            for _attribute_name, _attribute_value in h5_file.attrs.items()
        }
    return file_attributes


def _as_python_value(
    attribute_value: object,
) -> int | float | str:
    if isinstance(attribute_value, numpy.integer):
        python_value = int(attribute_value)
    elif isinstance(attribute_value, numpy.floating):
        python_value = float(attribute_value)
    else:
        python_value = str(attribute_value)
    return python_value


## } MODULE
