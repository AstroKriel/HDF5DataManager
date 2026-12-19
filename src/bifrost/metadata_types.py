## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import dataclasses

## local
from bifrost import layout_rules

##
## === DATA TYPES
##


@dataclasses.dataclass(frozen=True)
class Metadata:
    """
    The text every axis and dataset carries; each field is stored as an attribute of the same name.

    Fields
    ---
    - `units`:
        Free text, such as `g cm^-3`, `code`, or `1` for dimensionless values; never interpreted.

    - `latex_label`:
        Raw LaTeX without `$` delimiters.
    """

    units: str
    latex_label: str
    description: str | None = None

    def __post_init__(
        self,
    ) -> None:
        layout_rules.ensure_valid_units(self.units)
        layout_rules.ensure_valid_latex_label(self.latex_label)
        layout_rules.ensure_valid_description(self.description)


## } MODULE
