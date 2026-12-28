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
    manage_file,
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
        loaded_group = load_datasets.load_group(
            self.file_path,
            group_name="spectra",
        )
        self.assertEqual(
            [_loaded_dataset.name for _loaded_dataset in loaded_group.loaded_datasets],
            [build_test_files.SPECTRUM_NAME, "spectra/magnetic_energy"],
        )
        self.assertEqual(loaded_group.get_dataset("magnetic_energy").values.dtype, numpy.dtype(numpy.float32))

    def test_unknown_name_in_group_lists_what_it_holds(
        self,
    ):
        loaded_group = load_datasets.load_group(
            self.file_path,
            group_name="spectra",
        )
        with self.assertRaisesRegex(KeyError, "it holds \\['kinetic_energy', 'magnetic_energy'\\]"):
            loaded_group.get_dataset("kinetic")


class TestLoadDatasets_Edges(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        manage_file.create_file(self.file_path)
        manage_axes.add_axis(
            self.file_path,
            axis=axis_types.Axis(
                name="density_bins",
                values=numpy.array([0.5, 1.5, 2.5]),
                metadata=metadata_types.Metadata(
                    units="code",
                    latex_label=r"\rho",
                ),
                edges=numpy.array([0.0, 1.0, 2.0, 3.0]),
            ),
        )
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name="pdf",
            axis_names=("density_bins", ),
            metadata=metadata_types.Metadata(
                units="1",
                latex_label="p",
            ),
        )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_contiguous_values_keep_their_edges(
        self,
    ):
        pdf = load_datasets.load_dataset(
            self.file_path,
            dataset_name="pdf",
            axis_values={"density_bins": [1.5, 2.5]},
        )
        (density_bins, ) = pdf.axes
        numpy.testing.assert_array_equal(density_bins.edges, [1.0, 2.0, 3.0])

    def test_scattered_values_are_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "only a contiguous run"):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name="pdf",
                axis_values={"density_bins": [0.5, 2.5]},
            )


class TestLoadDatasets_Tolerance(unittest.TestCase):

    def setUp(
        self,
    ):
        ## times as a pipeline computes them: 0.1 * 3 is stored as 0.30000000000000004
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        self.time_values = numpy.array([0.1 * _index for _index in range(5)])
        build_test_files.create_spectrum_file(self.file_path)
        manage_axes.remove_axis_values(
            self.file_path,
            axis_name="time_snapshots",
            values=numpy.array(build_test_files.TIME_VALUES[1:]),
        )
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=self.time_values,
        )
        for time_value in self.time_values:
            build_test_files.fill_one_snapshot(
                self.file_path,
                time_value=float(time_value),
                offset=float(time_value),
            )

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_typed_value_selects_its_snapshot_and_drops_the_dimension(
        self,
    ):
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={"time_snapshots": 0.3},
        )
        self.assertEqual(spectrum.values.shape, (4, ))
        self.assertEqual([_axis.name for _axis in spectrum.axes], ["k"])
        numpy.testing.assert_allclose(spectrum.values, [1.3, 2.3, 3.3, 4.3])

    def test_range_end_includes_a_value_off_by_round_off(
        self,
    ):
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_ranges={
                "time_snapshots": axis_types.AxisRange(
                    minimum=0.1,
                    maximum=0.3,
                ),
            },
        )
        self.assertEqual(spectrum.axes[0].values.size, 3)

    def test_value_between_snapshots_names_the_nearest(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "0.35 \\(nearest 0.30000000000000004 and 0.4\\)"):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.35},
            )

    def test_exact_tolerance_refuses_round_off(
        self,
    ):
        with self.assertRaises(ValueError):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.3},
                value_tolerance=axis_types.ValueTolerance(),
            )

    def test_extending_by_a_round_off_twin_adds_nothing(
        self,
    ):
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=numpy.array([0.3]),
        )
        time_axis = manage_axes.load_axis(
            self.file_path,
            axis_name="time_snapshots",
        )
        self.assertEqual(time_axis.values.size, 5)

    def test_value_and_range_on_one_axis_are_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "both a value and a range"):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.3},
                axis_ranges={
                    "time_snapshots": axis_types.AxisRange(
                        minimum=0.1,
                        maximum=0.3,
                    ),
                },
            )

    def test_fill_at_a_typed_value_writes_its_snapshot(
        self,
    ):
        manage_datasets.fill_values(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={"time_snapshots": 0.3},
            values=numpy.zeros(4),
            overwrite=True,
        )
        spectrum = load_datasets.load_dataset(
            self.file_path,
            dataset_name=build_test_files.SPECTRUM_NAME,
            axis_values={"time_snapshots": self.time_values[3]},
        )
        numpy.testing.assert_array_equal(spectrum.values, numpy.zeros(4))

    def test_value_close_to_two_stored_values_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "0.25 \\(close to 0.2 and 0.30000000000000004\\)"):
            load_datasets.load_dataset(
                self.file_path,
                dataset_name=build_test_files.SPECTRUM_NAME,
                axis_values={"time_snapshots": 0.25},
                value_tolerance=axis_types.ValueTolerance(absolute=0.06),
            )

    def test_negative_tolerance_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "`relative` must be non-negative"):
            axis_types.ValueTolerance(relative=-1e-12)

    def test_non_finite_or_boolean_tolerance_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "`absolute` must be finite"):
            axis_types.ValueTolerance(absolute=float("inf"))
        with self.assertRaisesRegex(TypeError, "`absolute` must not be a boolean"):
            axis_types.ValueTolerance(absolute=True)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
