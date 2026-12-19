## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses
import typing

## third-party
import numpy
import numpy.typing

## local
from bifrost import layout_rules, metadata_types

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class Axis:
    """
    A named 1D array of sorted coordinates, with its metadata.

    Fields
    ---
    - `values`:
        Finite and strictly increasing; int32, int64, float32, or float64. Empty for an axis that is filled in as it
        goes, such as snapshot times.

    - `edges`:
        For an axis whose values are cell centres (such as shared PDF bins): the cell boundaries, one more than there
        are values, strictly increasing. An empty axis cannot carry them, since an axis with edges cannot be extended.

    - `value_names`:
        For an axis that stands for text (such as scheme names): one name per value.
    """

    name: str
    values: numpy.typing.NDArray[typing.Any]
    metadata: metadata_types.Metadata
    edges: numpy.typing.NDArray[numpy.float64] | None = None
    value_names: tuple[str, ...] | None = None

    def __post_init__(
        self,
    ) -> None:
        layout_rules.ensure_valid_axis_name(self.name)
        layout_rules.ensure_valid_axis_values(
            self.values,
            axis_name=self.name,
        )
        if not isinstance(self.metadata, metadata_types.Metadata):
            raise TypeError(
                f"`metadata` of axis `{self.name}` must be a `Metadata`; got `{type(self.metadata).__name__}`.",
            )
        if self.edges is not None:
            self._ensure_valid_edges(self.edges)
        if self.value_names is not None:
            self._ensure_valid_value_names(self.value_names)

    def _ensure_valid_edges(
        self,
        edges: numpy.typing.NDArray[numpy.float64],
    ) -> None:
        if not isinstance(edges, numpy.ndarray):
            raise TypeError(
                f"`edges` of axis `{self.name}` must be a numpy array; got `{type(edges).__name__}`.",
            )
        if self.values.size == 0:
            raise ValueError(
                f"axis `{self.name}` is empty, so it cannot carry `edges`; an axis with edges cannot be extended.",
            )
        expected_num_edges = self.values.size + 1
        if edges.shape != (expected_num_edges, ):
            raise ValueError(
                f"`edges` of axis `{self.name}` must hold {expected_num_edges} edges, one more than the values;"
                f" got shape {edges.shape}.",
            )
        edges_are_increasing = bool(numpy.all(numpy.diff(edges) > 0))
        if not edges_are_increasing:
            raise ValueError(f"`edges` of axis `{self.name}` must be strictly increasing.")

    def _ensure_valid_value_names(
        self,
        value_names: tuple[str, ...],
    ) -> None:
        if len(value_names) != self.values.size:
            raise ValueError(
                f"`value_names` of axis `{self.name}` must hold one name per value ({self.values.size}); got {len(value_names)}.",
            )
        value_names_are_text = all(
            isinstance(_value_name, str) and (_value_name.strip() != "") for _value_name in value_names
        )
        if not value_names_are_text:
            raise ValueError(f"`value_names` of axis `{self.name}` must all be non-empty strings.")


@dataclasses.dataclass(frozen=True)
class AxisRange:
    """
    The entries of an axis from `minimum` to `maximum`, both included.

    Each bound also includes a stored value within the `ValueTolerance` it is used with, so `maximum=0.3` includes a
    stored `0.30000000000000004`.
    """

    minimum: float
    maximum: float

    def __post_init__(
        self,
    ) -> None:
        minimum_is_finite = bool(numpy.isfinite(self.minimum))
        maximum_is_finite = bool(numpy.isfinite(self.maximum))
        if (not minimum_is_finite) or (not maximum_is_finite):
            raise ValueError(
                f"`minimum` and `maximum` must be finite; got {self.minimum} and {self.maximum}.",
            )
        if self.minimum > self.maximum:
            raise ValueError(f"`minimum` must not be above `maximum`; got {self.minimum} and {self.maximum}.")


@dataclasses.dataclass(frozen=True)
class ValueTolerance:
    """
    How close a requested axis value must be to a stored one to match it: within `absolute` plus `relative` times
    the size of the stored value. A request within tolerance of two stored values is refused as ambiguous.
    """

    absolute: float = 0.0
    relative: float = 0.0

    def __post_init__(
        self,
    ) -> None:
        for field_name, field_value in (("absolute", self.absolute), ("relative", self.relative)):
            field_is_valid = bool(numpy.isfinite(field_value)) and (field_value >= 0.0)
            if not field_is_valid:
                raise ValueError(f"`{field_name}` must be finite and at least 0; got {field_value}.")

    def get_allowed_difference(
        self,
        *,
        reference_value: float,
    ) -> float:
        allowed_difference = self.absolute + self.relative * abs(reference_value)
        return allowed_difference


##
## === CONSTANTS
##

## absorbs float64 round-off, such as `0.1 * 3` stored as `0.30000000000000004`
DEFAULT_VALUE_TOLERANCE: ValueTolerance = ValueTolerance(relative=1e-12)

## } MODULE
