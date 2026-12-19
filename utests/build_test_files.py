## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import pathlib

## third-party
import numpy

## local
from bifrost import (
    axis_types,
    manage_axes,
    manage_datasets,
    manage_file,
    metadata_types,
)

##
## === CONSTANTS
##

SPECTRUM_NAME: str = "spectra/kinetic_energy"
TIME_VALUES: tuple[float, ...] = (0.0, 1.0, 2.0)
K_VALUES: tuple[int, ...] = (1, 2, 3, 4)

##
## === BUILD
##


def create_spectrum_file(
    file_path: pathlib.Path,
) -> None:
    """Create a file with a `time_snapshots` axis, a `k` axis, and an empty `(time_snapshots, k)` spectrum."""
    manage_file.create_file(file_path)
    manage_axes.add_axis(
        file_path,
        axis=axis_types.Axis(
            name="time_snapshots",
            values=numpy.array(TIME_VALUES),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label="t",
            ),
        ),
    )
    manage_axes.add_axis(
        file_path,
        axis=axis_types.Axis(
            name="k",
            values=numpy.array(K_VALUES),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label="k",
            ),
        ),
    )
    manage_datasets.add_dataset(
        file_path,
        dataset_name=SPECTRUM_NAME,
        axis_names=("time_snapshots", "k"),
        metadata=metadata_types.Metadata(
            units="code",
            latex_label=r"E_\mathrm{kin}(k)",
        ),
    )


def fill_one_snapshot(
    file_path: pathlib.Path,
    *,
    time_value: float,
    offset: float = 0.0,
) -> None:
    """Fill the spectrum at one snapshot with `offset + [1, 2, 3, 4]`."""
    manage_datasets.fill_values(
        file_path,
        dataset_name=SPECTRUM_NAME,
        axis_values={"time_snapshots": time_value},
        values=offset + numpy.array(K_VALUES, dtype=numpy.float64),
    )


## } MODULE
