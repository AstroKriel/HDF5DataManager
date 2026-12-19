## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import tempfile
import unittest

## third-party
import h5py
import numpy
import numpy.typing

## local
import build_test_files
from bifrost import load_datasets, manage_datasets, metadata_types

##
## === TEST SUITE
##


class TestManageDatasets_Add(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        build_test_files.create_spectrum_file(self.file_path)

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_new_dataset_is_all_gaps_and_unstored(
        self,
    ):
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        self.assertTrue(bool(numpy.all(numpy.isnan(spectrum.values))))
        with h5py.File(self.file_path, "r") as h5_file:
            h5_spectrum = h5_file[build_test_files.SPECTRUM_NAME]
            assert isinstance(h5_spectrum, h5py.Dataset)
            self.assertEqual(h5_spectrum.id.get_storage_size(), 0)

    def test_identical_repeat_does_nothing(
        self,
    ):
        build_test_files.fill_one_snapshot(
            self.file_path,
            time_value=1.0,
        )
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_names=("time_snapshots", "k"),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label=r"E_\mathrm{kin}(k)",
            ),
        )
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        numpy.testing.assert_array_equal(spectrum.values[1], [1.0, 2.0, 3.0, 4.0])

    def test_repeat_with_other_units_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "`units` is `code`, not `cm\\^2`"):
            manage_datasets.add_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_names=("time_snapshots", "k"),
                metadata=metadata_types.Metadata(
                    units="cm^2",
                    latex_label=r"E_\mathrm{kin}(k)",
                ),
            )

    def test_name_of_an_axis_or_group_is_refused(
        self,
    ):
        for taken_name in ["spectra", "k", "k/power"]:
            with self.subTest(taken_name=taken_name):
                with self.assertRaises(ValueError):
                    manage_datasets.add_dataset(
                        self.file_path,
                        dataset_name=taken_name,
                        axis_names=("k", ),
                        metadata=metadata_types.Metadata(
                            units="code",
                            latex_label="P",
                        ),
                    )

    def test_missing_axis_is_refused(
        self,
    ):
        with self.assertRaises(KeyError):
            manage_datasets.add_dataset(
                self.file_path,
                dataset_name="spectra/magnetic_energy",
                axis_names=("time_monitor", "k"),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label="E_mag",
                ),
            )

    def test_integer_dataset_is_refused(
        self,
    ):
        with self.assertRaises(TypeError):
            manage_datasets.add_dataset(
                self.file_path,
                dataset_name="step_index",
                axis_names=("time_snapshots", ),
                metadata=metadata_types.Metadata(
                    units="1",
                    latex_label="n",
                ),
                dtype=numpy.int64,  # pyright: ignore[reportArgumentType]
            )


class TestManageDatasets_Fill(unittest.TestCase):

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

    def _load_values(
        self,
    ) -> numpy.typing.NDArray[numpy.float64]:
        return load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        ).values

    def test_filling_filled_entries_needs_overwrite(
        self,
    ):
        with self.assertRaises(ValueError):
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=1.0,
                offset=10.0,
            )
        manage_datasets.fill_values(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={"time_snapshots": 1.0},
            values=numpy.zeros(4),
            overwrite=True,
        )
        numpy.testing.assert_array_equal(self._load_values()[1], numpy.zeros(4))

    def test_refused_fill_names_the_filled_time(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "already filled at `time_snapshots` 1.0;"):
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=1.0,
            )

    def test_refused_block_fill_names_each_partly_filled_axis(
        self,
    ):
        manage_datasets.fill_values(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={
                "time_snapshots": 0.0,
                "k": 4,
            },
            values=numpy.asarray(1.0),
        )
        with self.assertRaisesRegex(ValueError, "already filled at `time_snapshots` 0.0 and `k` 4"):
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.0},
                values=numpy.ones(4),
            )

    def test_several_axis_values_fill_a_block(
        self,
    ):
        manage_datasets.fill_values(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={
                "time_snapshots": [0.0, 2.0],
                "k": [1, 4],
            },
            values=numpy.array([[1.0, 2.0], [3.0, 4.0]]),
        )
        values = self._load_values()
        numpy.testing.assert_array_equal(values[[0, 0, 2, 2], [0, 3, 0, 3]], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(bool(numpy.isnan(values[0, 1])))

    def test_wrong_length_names_the_axis(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "3 entries along axis `k`, where 4 are selected"):
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.0},
                values=numpy.ones(3),
            )

    def test_wrong_number_of_dimensions_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "one dimension per axis"):
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.0},
                values=numpy.ones((1, 4)),
            )

    def test_one_element_array_for_a_single_entry_is_refused(
        self,
    ):
        with self.assertRaisesRegex(
                ValueError,
                "must be a single value \\(shape \\(\\)\\), since every axis",
        ):
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={
                    "time_snapshots": 0.0,
                    "k": 1,
                },
                values=numpy.array([1.0]),
            )

    def test_axis_value_not_stored_is_refused(
        self,
    ):
        with self.assertRaises(ValueError):
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=0.5,
            )

    def test_nan_values_are_refused(
        self,
    ):
        with self.assertRaises(ValueError):
            manage_datasets.fill_values(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.0},
                values=numpy.array([1.0, numpy.nan, 3.0, 4.0]),
            )

    def test_clearing_turns_entries_back_into_gaps(
        self,
    ):
        manage_datasets.clear_values(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={"time_snapshots": 1.0},
        )
        self.assertTrue(bool(numpy.all(numpy.isnan(self._load_values()))))


class TestManageDatasets_Remove(unittest.TestCase):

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
        )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_removing_a_dataset_keeps_its_group_while_used(
        self,
    ):
        manage_datasets.remove_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        self.assertEqual(manage_datasets.get_dataset_names(self.file_path), ["spectra/magnetic_energy"])

    def test_removing_a_group_removes_every_dataset_and_the_group(
        self,
    ):
        manage_datasets.remove_group(
            self.file_path,
            group_name="spectra",
        )
        self.assertEqual(manage_datasets.get_dataset_names(self.file_path), [])
        with h5py.File(self.file_path, "r") as h5_file:
            self.assertNotIn("spectra", h5_file)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
