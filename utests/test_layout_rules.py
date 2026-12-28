## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from bifrost import axis_types, layout_rules, metadata_types

##
## === TEST SUITE
##


class TestLayoutRules_Names(unittest.TestCase):

    def test_snake_case_names_pass(
        self,
    ):
        layout_rules.ensure_valid_axis_name("time_snapshots")
        layout_rules.ensure_valid_dataset_name("pdfs/magnetic_curvature/bin_centers")

    def test_bad_names_raise(
        self,
    ):
        for bad_name in ["Time", "1time", "time-snapshots", "", "time/snapshots"]:
            with self.subTest(bad_name=bad_name):
                with self.assertRaises(ValueError):
                    layout_rules.ensure_valid_axis_name(bad_name)

    def test_dataset_name_with_empty_part_raises(
        self,
    ):
        with self.assertRaises(ValueError):
            layout_rules.ensure_valid_dataset_name("spectra//kinetic_energy")


class TestLayoutRules_Metadata(unittest.TestCase):

    def test_any_non_empty_units_pass(
        self,
    ):
        for units in ["g cm^-3", "code", "1"]:
            with self.subTest(units=units):
                layout_rules.ensure_valid_units(units)

    def test_empty_units_raise(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "`units` must not be blank. Use `1`"):
            layout_rules.ensure_valid_units(" ")

    def test_metadata_checks_its_fields(
        self,
    ):
        for units, latex_label in [("", "k"), ("code", "$k$")]:
            with self.subTest(
                    units=units,
                    latex_label=latex_label,
            ):
                with self.assertRaises(ValueError):
                    metadata_types.Metadata(
                        units=units,
                        latex_label=latex_label,
                    )

    def test_latex_label_rules(
        self,
    ):
        layout_rules.ensure_valid_latex_label(r"E_\mathrm{kin}")
        for bad_label in ["$E$", r"\frac{a", ""]:
            with self.subTest(bad_label=bad_label):
                with self.assertRaises(ValueError):
                    layout_rules.ensure_valid_latex_label(bad_label)


class TestLayoutRules_Values(unittest.TestCase):

    def test_axis_values_must_increase(
        self,
    ):
        with self.assertRaises(ValueError):
            layout_rules.ensure_valid_axis_values(
                numpy.array([0.0, 2.0, 1.0]),
                axis_name="time",
            )

    def test_axis_values_must_be_finite(
        self,
    ):
        with self.assertRaises(ValueError):
            layout_rules.ensure_valid_axis_values(
                numpy.array([0.0, numpy.nan]),
                axis_name="time",
            )

    def test_axis_values_reject_other_dtypes(
        self,
    ):
        with self.assertRaises(TypeError):
            layout_rules.ensure_valid_axis_values(
                numpy.array([True, False]),
                axis_name="flags",
            )

    def test_datasets_must_hold_nan(
        self,
    ):
        with self.assertRaises(TypeError):
            layout_rules.ensure_valid_dataset_dtype(
                numpy.dtype(numpy.int64),
                dataset_name="step_index",
            )


class TestLayoutRules_ChunkSizing(unittest.TestCase):

    def test_growing_dimension_is_lengthened_to_the_target(
        self,
    ):
        chunk_shape = layout_rules.ChunkSizing(target_bytes=65536).get_chunk_shape(
            shape=(0, 64),
            itemsize=8,
        )
        self.assertEqual(chunk_shape, (128, 64))

    def test_fixed_dataset_below_the_target_is_one_chunk(
        self,
    ):
        chunk_shape = layout_rules.DEFAULT_CHUNK_SIZING.get_chunk_shape(
            shape=(3, 4),
            itemsize=8,
        )
        self.assertEqual(chunk_shape, (3, 4))

    def test_entry_above_the_target_is_split(
        self,
    ):
        ## one 1024^2 float64 slice is 8 MiB: halving its longest dimension three times reaches 1 MiB
        chunk_shape = layout_rules.DEFAULT_CHUNK_SIZING.get_chunk_shape(
            shape=(0, 1024, 1024),
            itemsize=8,
        )
        self.assertEqual(chunk_shape, (1, 256, 512))

    def test_target_outside_the_hdf5_limits_is_refused(
        self,
    ):
        for target_bytes in (0, 2**32):
            with self.subTest(target_bytes=target_bytes):
                with self.assertRaises(ValueError):
                    layout_rules.ChunkSizing(target_bytes=target_bytes)


class TestAxisTypes_Axis(unittest.TestCase):

    def test_edges_need_one_more_value(
        self,
    ):
        axis_types.Axis(
            name="density_bins",
            values=numpy.array([0.5, 1.5]),
            metadata=metadata_types.Metadata(
                units="1",
                latex_label=r"\rho",
            ),
            edges=numpy.array([0.0, 1.0, 2.0]),
        )
        with self.assertRaises(ValueError):
            axis_types.Axis(
                name="density_bins",
                values=numpy.array([0.5, 1.5]),
                metadata=metadata_types.Metadata(
                    units="1",
                    latex_label=r"\rho",
                ),
                edges=numpy.array([0.0, 1.0]),
            )

    def test_value_names_need_one_per_value(
        self,
    ):
        with self.assertRaises(ValueError):
            axis_types.Axis(
                name="scheme",
                values=numpy.array([0, 1]),
                metadata=metadata_types.Metadata(
                    units="1",
                    latex_label="scheme",
                ),
                value_names=("plm", ),
            )

    def test_blank_value_name_is_refused(
        self,
    ):
        with self.assertRaisesRegex(ValueError, "`scheme.value_names\\[1\\]` must not be blank"):
            axis_types.Axis(
                name="scheme",
                values=numpy.array([0, 1]),
                metadata=metadata_types.Metadata(
                    units="1",
                    latex_label="s",
                ),
                value_names=("plm", " "),
            )

    def test_axis_range_rejects_reversed_bounds(
        self,
    ):
        with self.assertRaises(ValueError):
            axis_types.AxisRange(
                minimum=2.0,
                maximum=1.0,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
