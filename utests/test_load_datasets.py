## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest

## third-party
import numpy

## local
import build_test_files
from bifrost import (
    axis_types,
    load_datasets,
    manage_datasets,
    metadata_types,
)

##
## === TEST SUITE
##


class TestLoadDatasets_Ranges(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        build_test_files.create_spectrum_file(self.file_path)
        for time_value in build_test_files.TIME_VALUES:
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=time_value,
                offset=10.0 * time_value,
            )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_whole_dataset_comes_with_axes_and_metadata(
        self,
    ):
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        self.assertEqual([_axis.name for _axis in spectrum.axes], ["time_snapshots", "k"])
        self.assertEqual(spectrum.metadata.units, "code")
        self.assertEqual(spectrum.metadata.latex_label, r"E_\mathrm{kin}(k)")
        self.assertEqual(spectrum.values.shape, (3, 4))

    def test_range_includes_both_ends(
        self,
    ):
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_ranges={
                "time_snapshots": axis_types.AxisRange(
                    minimum=1.0,
                    maximum=2.0,
                ),
                "k": axis_types.AxisRange(
                    minimum=2,
                    maximum=2,
                ),
            },
        )
        numpy.testing.assert_array_equal(spectrum.axes[0].values, [1.0, 2.0])
        numpy.testing.assert_array_equal(spectrum.axes[1].values, [2])
        numpy.testing.assert_array_equal(spectrum.values, [[12.0], [22.0]])

    def test_range_with_no_values_is_refused(
        self,
    ):
        with self.assertRaises(ValueError):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_ranges={
                    "time_snapshots": axis_types.AxisRange(
                        minimum=0.2,
                        maximum=0.8,
                    ),
                },
            )

    def test_unknown_axis_is_refused(
        self,
    ):
        with self.assertRaises(KeyError):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_ranges={
                    "position_x": axis_types.AxisRange(
                        minimum=0.0,
                        maximum=1.0,
                    ),
                },
            )


class TestLoadDatasets_Group(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        build_test_files.create_spectrum_file(self.file_path)
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name="spectra/magnetic_energy",
            axis_names=("time_snapshots", "k"),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label=r"E_\mathrm{mag}(k)",
            ),
            dtype=numpy.float32,
        )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_group_loads_every_dataset_in_its_stored_dtype(
        self,
    ):
        loaded_datasets = load_datasets.load_group(
            self.file_path,
            group_name="spectra",
        )
        self.assertEqual(sorted(loaded_datasets), [build_test_files.SPECTRUM_NAME, "spectra/magnetic_energy"])
        self.assertEqual(loaded_datasets["spectra/magnetic_energy"].values.dtype, numpy.dtype(numpy.float32))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
