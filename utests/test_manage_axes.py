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
    manage_axes,
    manage_datasets,
    metadata_types,
)

##
## === TEST SUITE
##


class TestManageAxes_Add(unittest.TestCase):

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

    def test_axis_round_trips_with_its_dtype(
        self,
    ):
        axis = manage_axes.load_axis(
            self.file_path,
            axis_name="k",
        )
        self.assertEqual(axis.values.dtype, numpy.dtype(numpy.int64))
        numpy.testing.assert_array_equal(axis.values, build_test_files.K_VALUES)
        self.assertEqual(axis.metadata.latex_label, "k")

    def _add_k_axis(
        self,
        *,
        values: list[int],
        units: str = "code",
    ) -> None:
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="k",
                values=numpy.array(values),
                metadata=metadata_types.Metadata(
                    units=units,
                    latex_label="k",
                ),
            ),
        )

    def test_identical_repeat_does_nothing(
        self,
    ):
        self._add_k_axis(values=list(build_test_files.K_VALUES))
        axis = manage_axes.load_axis(
            self.file_path,
            axis_name="k",
        )
        numpy.testing.assert_array_equal(axis.values, build_test_files.K_VALUES)

    def test_repeat_after_extending_does_nothing(
        self,
    ):
        manage_axes.extend_axis(
            self.file_path,
            axis_name="k",
            new_values=numpy.array([5]),
        )
        self._add_k_axis(values=list(build_test_files.K_VALUES))
        axis = manage_axes.load_axis(
            self.file_path,
            axis_name="k",
        )
        numpy.testing.assert_array_equal(axis.values, [1, 2, 3, 4, 5])

    def test_repeat_with_other_units_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "`units` is `code`, not `cm`"):
            self._add_k_axis(
                values=list(build_test_files.K_VALUES),
                units="cm",
            )

    def test_repeat_with_a_value_not_held_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "already exists without \\[5\\]"):
            self._add_k_axis(values=[1, 2, 3, 5])

    def test_name_of_a_dataset_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "already used by a dataset or group"):
            manage_axes.add_axis(
                self.file_path,
                axis=axis_types.Axis(
                    name="spectra",
                    values=numpy.array([1.0]),
                    metadata=metadata_types.Metadata(
                        units="code",
                        latex_label="s",
                    ),
                ),
            )

    def test_edges_and_value_names_round_trip(
        self,
    ):
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="density_bins",
                values=numpy.array([0.5, 1.5]),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label=r"\rho",
                ),
                edges=numpy.array([0.0, 1.0, 2.0]),
            ),
        )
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
        density_bins = manage_axes.load_axis(
            self.file_path,
            axis_name="density_bins",
        )
        scheme = manage_axes.load_axis(
            self.file_path,
            axis_name="scheme",
        )
        numpy.testing.assert_array_equal(density_bins.edges, [0.0, 1.0, 2.0])
        self.assertEqual(scheme.value_names, ("plm", "ppm"))


class TestManageAxes_Extend(unittest.TestCase):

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

    def _load_spectrum(
        self,
    ) -> load_datasets.LoadedDataset:
        return load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )

    def test_appending_grows_every_dataset_with_gaps(
        self,
    ):
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=numpy.array([3.0, 4.0]),
        )
        spectrum = self._load_spectrum()
        numpy.testing.assert_array_equal(spectrum.axes[0].values, [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(spectrum.values.shape, (5, 4))
        numpy.testing.assert_array_equal(spectrum.values[1], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(bool(numpy.all(numpy.isnan(spectrum.values[3:]))))

    def test_inserting_keeps_values_at_their_coordinates(
        self,
    ):
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=numpy.array([0.5]),
        )
        spectrum = self._load_spectrum()
        numpy.testing.assert_array_equal(spectrum.axes[0].values, [0.0, 0.5, 1.0, 2.0])
        numpy.testing.assert_array_equal(spectrum.values[2], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(bool(numpy.all(numpy.isnan(spectrum.values[1]))))

    def test_values_already_held_are_refused(
        self,
    ):
        with self.assertRaises(ValueError):
            manage_axes.extend_axis(
                self.file_path,
                axis_name="time_snapshots",
                new_values=numpy.array([2.0, 3.0]),
            )

    def test_values_that_change_on_cast_are_refused(
        self,
    ):
        with self.assertRaises(ValueError):
            manage_axes.extend_axis(
                self.file_path,
                axis_name="k",
                new_values=numpy.array([5.5]),
            )

    def test_axis_with_value_names_needs_new_value_names(
        self,
    ):
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="scheme",
                values=numpy.array([0, 2]),
                metadata=metadata_types.Metadata(
                    units="1",
                    latex_label="scheme",
                ),
                value_names=("plm", "weno"),
            ),
        )
        with self.assertRaises(ValueError):
            manage_axes.extend_axis(
                self.file_path,
                axis_name="scheme",
                new_values=numpy.array([1]),
            )
        manage_axes.extend_axis(
            self.file_path,
            axis_name="scheme",
            new_values=numpy.array([1]),
            new_value_names=("ppm", ),
        )
        scheme = manage_axes.load_axis(
            self.file_path,
            axis_name="scheme",
        )
        self.assertEqual(scheme.value_names, ("plm", "ppm", "weno"))


class TestManageAxes_Remove(unittest.TestCase):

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

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_axis_in_use_is_kept(
        self,
    ):
        with self.assertRaises(ValueError):
            manage_axes.remove_axis(
                self.file_path,
                axis_name="k",
            )

    def test_unused_axis_is_removed(
        self,
    ):
        manage_datasets.remove_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        manage_axes.remove_axis(
            self.file_path,
            axis_name="k",
        )
        self.assertEqual(manage_axes.get_axis_names(self.file_path), ["time_snapshots"])

    def test_removing_values_drops_the_same_entries_everywhere(
        self,
    ):
        manage_axes.remove_axis_values(
            self.file_path,
            axis_name="time_snapshots",
            values=numpy.array([0.0, 1.0]),
        )
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
        )
        numpy.testing.assert_array_equal(spectrum.axes[0].values, [2.0])
        numpy.testing.assert_array_equal(spectrum.values, [[1.0, 2.0, 3.0, 4.0]])

    def test_removing_every_value_is_refused(
        self,
    ):
        with self.assertRaises(ValueError):
            manage_axes.remove_axis_values(
                self.file_path,
                axis_name="time_snapshots",
                values=numpy.array(build_test_files.TIME_VALUES),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
