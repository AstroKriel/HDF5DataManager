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
    copy_file,
    inspect_file,
    manage_axes,
    manage_datasets,
    metadata_types,
)

##
## === TEST SUITE
##


class TestInspectFile_Summary(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        build_test_files.create_spectrum_file(self.file_path)
        build_test_files.fill_one_snapshot(
            self.file_path,
            time_value=1.0,
        )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_summary_names_axes_and_counts_filled_entries(
        self,
    ):
        file_summary = inspect_file.get_file_summary(self.file_path)
        self.assertEqual([_axis.name for _axis in file_summary.axis_summaries], ["k", "time_snapshots"])
        (spectrum_summary, ) = file_summary.dataset_summaries
        self.assertEqual(spectrum_summary.axis_names, ("time_snapshots", "k"))
        self.assertEqual(spectrum_summary.shape, (3, 4))
        self.assertEqual(spectrum_summary.num_entries, 12)
        self.assertEqual(spectrum_summary.num_filled_entries, 4)

    def test_removed_data_shows_as_unused_space(
        self,
    ):
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="position_x",
                values=numpy.arange(256.0),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label="x",
                ),
            ),
        )
        for dataset_name in ("slices/density", "slices/pressure"):
            manage_datasets.add_dataset(
                self.file_path,
                dataset_name=dataset_name,
                axis_names=("position_x", "k"),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label=r"\rho",
                ),
            )
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=dataset_name,
                values=numpy.ones((256, 4)),
            )
        unused_bytes_before = inspect_file.get_file_summary(self.file_path).unused_bytes
        manage_datasets.remove_dataset(
            self.file_path,
            dataset_name="slices/density",
        )
        unused_bytes_after = inspect_file.get_file_summary(self.file_path).unused_bytes
        self.assertGreaterEqual(unused_bytes_after - unused_bytes_before, 256 * 4 * 8)

    def test_fresh_file_has_no_small_chunks(
        self,
    ):
        file_summary = inspect_file.get_file_summary(self.file_path)
        self.assertEqual(file_summary.names_with_small_chunks, ())

    def test_grown_dataset_is_named_until_repacked(
        self,
    ):
        ## the spectrum was created on 3 time values, so its chunks hold 3 entries; 60 more snapshots give 21 chunks
        new_time_values = 3.0 + numpy.arange(60.0)
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=new_time_values,
        )
        for time_value in new_time_values.tolist():
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=time_value,
            )
        file_summary = inspect_file.get_file_summary(self.file_path)
        self.assertEqual(
            file_summary.names_with_small_chunks,
            ("time_snapshots", build_test_files.SPECTRUM_NAME),
        )
        copy_file.repack_file(self.file_path)
        repacked_summary = inspect_file.get_file_summary(self.file_path)
        self.assertEqual(repacked_summary.names_with_small_chunks, ())

    def test_bookkeeping_alone_is_not_worth_repacking(
        self,
    ):
        file_summary = inspect_file.get_file_summary(self.file_path)
        self.assertGreater(file_summary.unused_bytes, 0)
        self.assertFalse(inspect_file.check_repack_is_worthwhile(file_summary))

    def test_removing_most_of_a_large_file_is_worth_repacking(
        self,
    ):
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="position_x",
                values=numpy.arange(65536.0),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label="x",
                ),
            ),
        )
        for dataset_name in ("slices/density", "slices/pressure"):
            manage_datasets.add_dataset(
                self.file_path,
                dataset_name=dataset_name,
                axis_names=("position_x", "k"),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label=r"\rho",
                ),
            )
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=dataset_name,
                values=numpy.ones((65536, 4)),
            )
        manage_datasets.remove_dataset(
            self.file_path,
            dataset_name="slices/density",
        )
        file_summary = inspect_file.get_file_summary(self.file_path)
        self.assertTrue(inspect_file.check_repack_is_worthwhile(file_summary))

    def test_axis_summary_carries_value_names_and_empty_range(
        self,
    ):
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="scheme",
                values=numpy.array([0, 1]),
                metadata=metadata_types.Metadata(
                    units="1",
                    latex_label="scheme",
                ),
                value_names=("plm", "ppm"),
            ),
        )
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="time",
                values=numpy.array([], dtype=numpy.float64),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label="t",
                ),
            ),
        )
        file_summary = inspect_file.get_file_summary(self.file_path)
        axis_summaries = {_axis_summary.name: _axis_summary for _axis_summary in file_summary.axis_summaries}
        self.assertEqual(axis_summaries["scheme"].value_names, ("plm", "ppm"))
        self.assertIsNone(axis_summaries["time"].minimum)
        self.assertEqual(axis_summaries["time"].length, 0)


class TestInspectFile_Detail(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        build_test_files.create_spectrum_file(self.file_path)
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=numpy.array([3.0, 4.0]),
        )
        for time_value in (1.0, 4.0):
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=time_value,
            )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_detail_summarises_values_and_coverage(
        self,
    ):
        dataset_detail = inspect_file.get_dataset_detail(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        self.assertEqual(dataset_detail.minimum, 1.0)
        self.assertEqual(dataset_detail.maximum, 4.0)
        self.assertEqual(dataset_detail.median, 2.5)
        time_coverage, k_coverage = dataset_detail.axis_coverages
        self.assertEqual(time_coverage.num_filled_entries, 2)
        self.assertEqual(time_coverage.gap_ranges, ((0.0, 0.0), (2.0, 3.0)))
        self.assertEqual(k_coverage.gap_ranges, ())

    def test_empty_dataset_has_no_value_summary(
        self,
    ):
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name="spectra/magnetic_energy",
            axis_names=("time_snapshots", "k"),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label=r"E_\mathrm{mag}(k)",
            ),
        )
        dataset_detail = inspect_file.get_dataset_detail(
            self.file_path,
            dataset_name="spectra/magnetic_energy",
        )
        self.assertIsNone(dataset_detail.median)
        self.assertEqual(dataset_detail.dataset_summary.num_filled_entries, 0)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
