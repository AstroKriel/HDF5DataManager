## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import collections.abc
import dataclasses
import enum
import math
import string
import typing

## third-party
import numpy
import numpy.typing

##
## === CONSTANTS
##

LAYOUT_VERSION: int = 1
AXIS_DTYPES: tuple[numpy.dtype[typing.Any], ...] = (
    numpy.dtype(numpy.int32),
    numpy.dtype(numpy.int64),
    numpy.dtype(numpy.float32),
    numpy.dtype(numpy.float64),
)
DATASET_DTYPES: tuple[numpy.dtype[typing.Any], ...] = (
    numpy.dtype(numpy.float32),
    numpy.dtype(numpy.float64),
)
MAX_CHUNK_BYTES: int = 2**32
_NAME_FIRST_CHARS: str = string.ascii_lowercase
_NAME_CHARS: str = string.ascii_lowercase + string.digits + "_"

##
## === DATA TYPES
##


class AttributeNames(str, enum.Enum):
    """The attributes bifrost writes outside `Metadata`: on the file itself, and on axes only."""
    LAYOUT_VERSION = "bifrost_layout"
    FILE_DESCRIPTION = "description"
    EDGES = "edges"
    VALUE_NAMES = "value_names"
    CHUNK_TARGET_BYTES = "chunk_target_bytes"


@dataclasses.dataclass(frozen=True)
class ChunkSizing:
    """
    About how many bytes each chunk of a file holds; a chunk is the unit HDF5 reads and writes.

    Chunks follow the first dimension, along which entries are written one at a time (such as snapshots). A chunk
    starts as one entry along it; an entry larger than `target_bytes` is split by halving its longest dimension, and a
    smaller one is lengthened along the first dimension to about `target_bytes`, up to its length if it has values.
    The shape depends only on the current shape and `target_bytes`, so repacking recomputes it.
    """

    target_bytes: int = 1_048_576

    def __post_init__(
        self,
    ) -> None:
        target_is_valid = isinstance(self.target_bytes, int) and (1 <= self.target_bytes < MAX_CHUNK_BYTES)
        if not target_is_valid:
            raise ValueError(
                f"`target_bytes` must be an integer from 1 to below {MAX_CHUNK_BYTES}, the HDF5 limit;"
                f" got {self.target_bytes}.",
            )

    def get_chunk_shape(
        self,
        *,
        shape: tuple[int, ...],
        itemsize: int,
    ) -> tuple[int, ...]:
        chunk_shape = [1] + [max(_length, 1) for _length in shape[1:]]
        while (math.prod(chunk_shape) * itemsize > self.target_bytes) and (max(chunk_shape) > 1):
            longest_dimension = chunk_shape.index(max(chunk_shape))
            chunk_shape[longest_dimension] = math.ceil(chunk_shape[longest_dimension] / 2)
        entry_bytes = math.prod(chunk_shape) * itemsize
        num_entries_in_target = max(self.target_bytes // entry_bytes, 1)
        first_dimension_is_empty = shape[0] == 0
        if first_dimension_is_empty:
            chunk_shape[0] = num_entries_in_target
        else:
            chunk_shape[0] = min(num_entries_in_target, shape[0])
        return tuple(chunk_shape)


##
## === DEFAULTS
##

DEFAULT_CHUNK_SIZING: ChunkSizing = ChunkSizing()

##
## === NAMES
##


def check_name_part_is_valid(
    name_part: str,
) -> bool:
    """`True` iff `name_part` is snake_case: lowercase letters, digits, and `_`, starting with a letter."""
    name_part_is_empty = len(name_part) == 0
    if name_part_is_empty:
        name_part_is_valid = False
    else:
        first_char_is_letter = name_part[0] in _NAME_FIRST_CHARS
        chars_are_allowed = all(_char in _NAME_CHARS for _char in name_part)
        name_part_is_valid = first_char_is_letter and chars_are_allowed
    return name_part_is_valid


def ensure_valid_axis_name(
    axis_name: str,
) -> None:
    """Raise unless `axis_name` is one snake_case word group, with no `/`."""
    if not isinstance(axis_name, str):
        raise TypeError(f"`axis_name` must be a string; got `{type(axis_name).__name__}`.")
    name_is_valid = check_name_part_is_valid(axis_name)
    if not name_is_valid:
        raise ValueError(
            f"`axis_name` must be snake_case (lowercase letters, digits, and `_`, starting with a letter); got `{axis_name}`.",
        )


def ensure_valid_dataset_name(
    dataset_name: str,
) -> None:
    """Raise unless every `/`-separated part of `dataset_name` is snake_case."""
    if not isinstance(dataset_name, str):
        raise TypeError(f"`dataset_name` must be a string; got `{type(dataset_name).__name__}`.")
    name_parts = dataset_name.split("/")
    parts_are_valid = all(check_name_part_is_valid(_name_part) for _name_part in name_parts)
    if not parts_are_valid:
        raise ValueError(
            "`dataset_name` must be snake_case parts joined by `/` (lowercase letters, digits, and `_`, each part"
            f" starting with a letter); got `{dataset_name}`.",
        )


##
## === METADATA
##


def ensure_valid_units(
    units: str,
) -> None:
    """Raise unless `units` is non-empty text, such as `g cm^-3`, `code`, or `1` for dimensionless values."""
    if not isinstance(units, str):
        raise TypeError(f"`units` must be a string; got `{type(units).__name__}`.")
    if units.strip() == "":
        raise ValueError("`units` must not be empty; use `1` for dimensionless values.")


def ensure_valid_latex_label(
    latex_label: str,
) -> None:
    """Raise unless `latex_label` is non-empty raw LaTeX, without `$` delimiters and with balanced braces."""
    if not isinstance(latex_label, str):
        raise TypeError(f"`latex_label` must be a string; got `{type(latex_label).__name__}`.")
    if latex_label.strip() == "":
        raise ValueError("`latex_label` must not be empty.")
    if "$" in latex_label:
        raise ValueError(
            f"`latex_label` must not contain `$`; give the raw LaTeX content; got `{latex_label}`.",
        )
    num_open_braces = latex_label.count("{")
    num_close_braces = latex_label.count("}")
    if num_open_braces != num_close_braces:
        raise ValueError(f"`latex_label` has unbalanced braces; got `{latex_label}`.")


def ensure_valid_description(
    description: str | None,
) -> None:
    """Raise unless `description` is `None` or non-empty text."""
    if description is not None:
        _ensure_non_empty_description(description)


def _ensure_non_empty_description(
    description: str,
) -> None:
    if not isinstance(description, str):
        raise TypeError(f"`description` must be a string or `None`; got `{type(description).__name__}`.")
    if description.strip() == "":
        raise ValueError("`description` must not be empty; pass `None` to leave it out.")


##
## === VALUES
##


def ensure_valid_axis_values(
    values: numpy.typing.NDArray[typing.Any],
    *,
    axis_name: str,
) -> None:
    """Raise unless `values` is a 1D array of an allowed dtype, finite and strictly increasing; it may be empty."""
    if not isinstance(values, numpy.ndarray):
        raise TypeError(f"values of axis `{axis_name}` must be a numpy array; got `{type(values).__name__}`.")
    if values.dtype not in AXIS_DTYPES:
        raise TypeError(
            f"values of axis `{axis_name}` must be one of {[str(_dtype) for _dtype in AXIS_DTYPES]}; got `{values.dtype}`.",
        )
    if values.ndim != 1:
        raise ValueError(f"values of axis `{axis_name}` must be 1D; got shape {values.shape}.")
    values_are_finite = bool(numpy.all(numpy.isfinite(values)))
    if not values_are_finite:
        raise ValueError(f"values of axis `{axis_name}` must be finite.")
    values_are_increasing = bool(numpy.all(numpy.diff(values) > 0))
    if not values_are_increasing:
        raise ValueError(
            f"values of axis `{axis_name}` must be strictly increasing (sorted, with no repeats).",
        )


def ensure_valid_dataset_dtype(
    dtype: numpy.dtype[typing.Any],
    *,
    dataset_name: str,
) -> None:
    """Raise unless `dtype` can hold the NaN that marks a gap."""
    if dtype not in DATASET_DTYPES:
        raise TypeError(
            f"dataset `{dataset_name}` must be one of {[str(_dtype) for _dtype in DATASET_DTYPES]}, so gaps can be NaN;"
            f" got `{dtype}`.",
        )


def ensure_finite_values(
    values: numpy.typing.NDArray[typing.Any],
    *,
    dataset_name: str,
) -> None:
    """Raise unless every value is finite; gaps are cleared on purpose, never written as NaN."""
    values_are_finite = bool(numpy.all(numpy.isfinite(values)))
    if not values_are_finite:
        raise ValueError(
            f"values for dataset `{dataset_name}` must be finite; use `clear_values` to turn entries back into gaps.",
        )


##
## === REPEATS
##


def ensure_settings_match(
    *,
    subject: str,
    stored_settings: collections.abc.Mapping[str, typing.Any],
    given_settings: collections.abc.Mapping[str, typing.Any],
) -> None:
    """Raise unless every setting given for `subject`, which already exists, equals the stored one, naming each that differs."""
    mismatch_descriptions = [
        f"`{_setting_name}` is `{stored_settings[_setting_name]}`, not `{given_settings[_setting_name]}`"
        for _setting_name in stored_settings
        if stored_settings[_setting_name] != given_settings[_setting_name]
    ]
    if len(mismatch_descriptions) > 0:
        mismatch_text = "; ".join(mismatch_descriptions)
        raise ValueError(
            f"{subject} already exists with other settings: {mismatch_text}; fix the call, or remove it first.",
        )


## } MODULE
