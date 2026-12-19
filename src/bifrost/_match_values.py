## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import typing

## third-party
import numpy
import numpy.typing

## local
from bifrost import axis_types

##
## === MATCH VALUES
##


def get_nearest_indices(
    *,
    axis_values: numpy.typing.NDArray[typing.Any],
    requested_values: numpy.typing.NDArray[typing.Any],
) -> numpy.typing.NDArray[numpy.intp]:
    """Return, for each requested value, the index of the nearest stored value; `axis_values` must not be empty."""
    upper_indices = numpy.clip(
        numpy.searchsorted(axis_values, requested_values),
        0,
        axis_values.size - 1,
    )
    lower_indices = numpy.clip(
        upper_indices - 1,
        0,
        axis_values.size - 1,
    )
    upper_distances = numpy.abs(axis_values[upper_indices] - requested_values)
    lower_distances = numpy.abs(axis_values[lower_indices] - requested_values)
    nearest_indices = numpy.where(lower_distances < upper_distances, lower_indices, upper_indices)
    return nearest_indices


def get_stored_mask(
    *,
    axis_name: str,
    axis_values: numpy.typing.NDArray[typing.Any],
    requested_values: numpy.typing.NDArray[typing.Any],
    value_tolerance: axis_types.ValueTolerance,
) -> numpy.typing.NDArray[numpy.bool_]:
    """Return, for each requested value, whether a stored value lies within `value_tolerance` of it; raise if two do."""
    if axis_values.size == 0:
        stored_mask = numpy.zeros(requested_values.shape, dtype=bool)
    else:
        upper_indices = numpy.clip(
            numpy.searchsorted(axis_values, requested_values),
            0,
            axis_values.size - 1,
        )
        lower_indices = numpy.clip(
            upper_indices - 1,
            0,
            axis_values.size - 1,
        )
        upper_is_close = _get_close_mask(
            stored_values=axis_values[upper_indices],
            requested_values=requested_values,
            value_tolerance=value_tolerance,
        )
        lower_is_close = _get_close_mask(
            stored_values=axis_values[lower_indices],
            requested_values=requested_values,
            value_tolerance=value_tolerance,
        )
        ambiguous_mask = upper_is_close & lower_is_close & (upper_indices != lower_indices)
        values_are_ambiguous = bool(numpy.any(ambiguous_mask))
        if values_are_ambiguous:
            ambiguous_descriptions = [
                f"{_value} (close to {axis_values[_lower_index]} and {axis_values[_upper_index]})"
                for _value, _lower_index, _upper_index in zip(
                    requested_values[ambiguous_mask].tolist(),
                    lower_indices[ambiguous_mask].tolist(),
                    upper_indices[ambiguous_mask].tolist(),
                )
            ]
            raise ValueError(
                f"axis `{axis_name}` stores two values within tolerance of {'; '.join(ambiguous_descriptions)};"
                " tighten `value_tolerance`.",
            )
        stored_mask = upper_is_close | lower_is_close
    return stored_mask


def _get_close_mask(
    *,
    stored_values: numpy.typing.NDArray[typing.Any],
    requested_values: numpy.typing.NDArray[typing.Any],
    value_tolerance: axis_types.ValueTolerance,
) -> numpy.typing.NDArray[numpy.bool_]:
    allowed_differences = numpy.array(
        [
            value_tolerance.get_allowed_difference(reference_value=_stored_value)
            for _stored_value in stored_values.tolist()
        ],
        dtype=numpy.float64,
    )
    close_mask = numpy.abs(stored_values - requested_values) <= allowed_differences
    return close_mask


def get_matching_indices(
    *,
    axis_name: str,
    axis_values: numpy.typing.NDArray[typing.Any],
    requested_values: numpy.typing.NDArray[typing.Any],
    value_tolerance: axis_types.ValueTolerance,
) -> numpy.typing.NDArray[numpy.intp]:
    """Return the index of the stored value each requested value matches; raise, naming the nearest, if any has none."""
    stored_mask = get_stored_mask(
        axis_name=axis_name,
        axis_values=axis_values,
        requested_values=requested_values,
        value_tolerance=value_tolerance,
    )
    values_are_stored = bool(numpy.all(stored_mask))
    if not values_are_stored:
        raise ValueError(
            _describe_missing_values(
                axis_name=axis_name,
                axis_values=axis_values,
                missing_values=requested_values[~stored_mask],
            ),
        )
    matching_indices = get_nearest_indices(
        axis_values=axis_values,
        requested_values=requested_values,
    )
    return matching_indices


def _describe_missing_values(
    *,
    axis_name: str,
    axis_values: numpy.typing.NDArray[typing.Any],
    missing_values: numpy.typing.NDArray[typing.Any],
) -> str:
    if axis_values.size == 0:
        description = f"axis `{axis_name}` is empty, so it does not store {missing_values.tolist()}; extend the axis first."
    else:
        neighbour_descriptions = [
            f"{_value} (nearest {_format_neighbours(axis_values=axis_values, value=_value,)})"
            for _value in missing_values.tolist()
        ]
        description = (
            f"axis `{axis_name}` does not store {'; '.join(neighbour_descriptions)}; extend the axis first, or pick a"
            " stored value."
        )
    return description


def _format_neighbours(
    *,
    axis_values: numpy.typing.NDArray[typing.Any],
    value: float,
) -> str:
    upper_index = int(
        numpy.searchsorted(
            axis_values,
            value,
        ),
    )
    neighbour_values = axis_values[max(upper_index - 1, 0):upper_index + 1].tolist()
    neighbours_text = " and ".join(str(_neighbour_value) for _neighbour_value in neighbour_values)
    return neighbours_text


##
## === MATCH RANGES
##


def get_range_slice(
    axis: axis_types.Axis,
    *,
    axis_range: axis_types.AxisRange,
    value_tolerance: axis_types.ValueTolerance,
) -> slice:
    """Return the slice of `axis` inside `axis_range`, both ends included, each widened by `value_tolerance`."""
    if axis.values.size == 0:
        raise ValueError(
            f"axis `{axis.name}` is empty, so it stores no values from {axis_range.minimum} to {axis_range.maximum}.",
        )
    start_index = int(
        numpy.searchsorted(
            axis.values,
            axis_range.minimum - value_tolerance.get_allowed_difference(reference_value=axis_range.minimum),
            side="left",
        ),
    )
    stop_index = int(
        numpy.searchsorted(
            axis.values,
            axis_range.maximum + value_tolerance.get_allowed_difference(reference_value=axis_range.maximum),
            side="right",
        ),
    )
    if stop_index <= start_index:
        raise ValueError(
            f"axis `{axis.name}` stores no values from {axis_range.minimum} to {axis_range.maximum};"
            f" it spans {axis.values[0]} to {axis.values[-1]}.",
        )
    range_slice = slice(start_index, stop_index)
    return range_slice


## } MODULE
