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
import xarray

## local
import build_test_files
from bifrost import (
    axis_types,
    copy_file,
    load_datasets,
    manage_axes,
    manage_datasets,
    manage_file,
    metadata_types,
)

##
## === TEST SUITE
##


class TestCopyFile_Extract(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        self.output_path = pathlib.Path(self.temp_dir.name) / "part.h5"
        build_test_files.create_spectrum_file(self.file_path)
        manage_file.add_file_attributes(
            self.file_path,
            attributes={"mach": 5.0},
        )
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="time_monitor",
                values=numpy.linspace(0.0, 2.0, 21),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label="t",
                ),
            ),
        )
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name="time_series/kinetic_energy",
            axis_names=("time_monitor", ),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label=r"E_\mathrm{kin}",
            ),
        )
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

    def test_extract_keeps_only_the_chosen_data_and_its_axes(
        self,
    ):
        copy_file.extract_datasets(
            self.file_path,
            output_path=self.output_path,
            names=["spectra"],
            axis_ranges={
                "time_snapshots": axis_types.AxisRange(
                    minimum=1.0,
                    maximum=2.0,
                ),
            },
        )
        self.assertEqual(
            manage_datasets.get_dataset_names(self.output_path),
            [build_test_files.SPECTRUM_NAME],
        )
        self.assertEqual(manage_axes.get_axis_names(self.output_path), ["k", "time_snapshots"])
        spectrum = load_datasets.load_dataset(
            self.output_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        numpy.testing.assert_array_equal(spectrum.axes[0].values, [1.0, 2.0])
        numpy.testing.assert_array_equal(spectrum.values[0], [11.0, 12.0, 13.0, 14.0])
        self.assertEqual(manage_file.load_file_attributes(self.output_path)["mach"], 5.0)

    def test_extract_refuses_an_existing_output(
        self,
    ):
        self.output_path.touch()
        with self.assertRaises(FileExistsError):
            copy_file.extract_datasets(
                self.file_path,
                output_path=self.output_path,
                names=["spectra"],
            )

    def test_extract_refuses_unknown_names_and_leaves_no_partial_file(
        self,
    ):
        with self.assertRaises(KeyError):
            copy_file.extract_datasets(
                self.file_path,
                output_path=self.output_path,
                names=["profiles"],
            )
        self.assertFalse(self.output_path.exists())
        self.assertFalse(copy_file.get_partial_path(self.output_path).exists())

    def test_xarray_reads_the_axis_names(
        self,
    ):
        dataset = xarray.open_dataset(
            self.file_path,
            engine="h5netcdf",
            group="spectra",
        )
        self.assertEqual(dataset["kinetic_energy"].dims, ("time_snapshots", "k"))
        dataset.close()


class TestCopyFile_Repack(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        build_test_files.create_spectrum_file(self.file_path)
        build_test_files.fill_one_snapshot(
            self.file_path,
            time_value=2.0,
        )
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="position_x",
                values=numpy.arange(4096.0),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label="x",
                ),
            ),
        )
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name="profiles/density",
            axis_names=("position_x", ),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label=r"\rho",
            ),
        )
        manage_datasets.fill_values(
            self.file_path,
            dataset_name="profiles/density",
            values=numpy.ones(4096),
        )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_repack_reclaims_space_and_keeps_the_data(
        self,
    ):
        manage_datasets.remove_dataset(
            self.file_path,
            dataset_name="profiles/density",
        )
        repack_result = copy_file.repack_file(self.file_path)
        self.assertLess(repack_result.new_size_bytes, repack_result.old_size_bytes)
        self.assertEqual(manage_axes.get_axis_names(self.file_path), ["k", "position_x", "time_snapshots"])
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        numpy.testing.assert_array_equal(spectrum.values[2], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(bool(numpy.all(numpy.isnan(spectrum.values[:2]))))
        self.assertFalse(copy_file.get_partial_path(self.file_path).exists())


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
