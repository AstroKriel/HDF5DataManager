## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import os
import pathlib
import tempfile
import typing
import unittest
import unittest.mock

## third-party
import h5py
import numpy
import xarray

## local
import build_test_files
from bifrost import (
    axis_types,
    copy_file,
    layout_rules,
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

    def _get_spectrum_chunks(
        self,
        file_path: pathlib.Path,
    ) -> tuple[int, ...] | None:
        with h5py.File(file_path, "r") as h5_file:
            h5_spectrum = h5_file[build_test_files.SPECTRUM_NAME]
            if not isinstance(h5_spectrum, h5py.Dataset):
                self.fail("the spectrum is not an HDF5 dataset.")
            spectrum_chunks = h5_spectrum.chunks
        return spectrum_chunks

    def test_extract_and_insert_chunk_for_the_current_shape(
        self,
    ):
        ## a spectrum on a time axis that has values is chunked up to that length, whatever it was before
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
        manage_axes.extend_axis(
            self.file_path,
            axis_name="time_snapshots",
            new_values=numpy.array([0.5]),
        )
        self.assertEqual(self._get_spectrum_chunks(self.output_path), (2, 4))
        self.assertEqual(self._get_spectrum_chunks(self.file_path), (4, 4))

    def test_extract_with_a_chunk_target_records_it(
        self,
    ):
        ## one spectrum entry is 4 float64 values, 32 bytes, so a 64 byte target holds two entries
        copy_file.extract_datasets(
            self.file_path,
            output_path=self.output_path,
            names=["spectra"],
            chunk_sizing=layout_rules.ChunkSizing(target_bytes=64),
        )
        self.assertEqual(self._get_spectrum_chunks(self.output_path), (2, 4))
        self.assertEqual(
            manage_file.load_file_attributes(
                self.output_path,
            )[layout_rules.AttributeNames.CHUNK_TARGET_BYTES.value],
            64,
        )
        self.assertEqual(self._get_spectrum_chunks(self.file_path), (3, 4))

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

    def test_repack_with_a_chunk_target_re_chunks_the_file(
        self,
    ):
        ## the 4096-value profile is one 32 KiB chunk at the default; a 1 KiB target splits it into chunks of 128
        copy_file.repack_file(
            self.file_path,
            chunk_sizing=layout_rules.ChunkSizing(target_bytes=1024),
        )
        with h5py.File(self.file_path, "r") as h5_file:
            h5_profile = h5_file["profiles/density"]
            if not isinstance(h5_profile, h5py.Dataset):
                self.fail("the profile is not an HDF5 dataset.")
            profile_chunks = h5_profile.chunks
        self.assertEqual(profile_chunks, (128, ))
        self.assertEqual(
            manage_file.load_file_attributes(
                self.file_path,
            )[layout_rules.AttributeNames.CHUNK_TARGET_BYTES.value],
            1024,
        )
        profile = load_datasets.load_dataset(
            self.file_path,
            dataset_name="profiles/density",
        )
        numpy.testing.assert_array_equal(profile.values, numpy.ones(4096))

    def test_repack_refuses_a_file_that_keeps_being_written(
        self,
    ):
        ## the file was written moments ago in setUp, and the wait for it to go unwritten is cut short
        with unittest.mock.patch.object(manage_file, "LOCK_WAIT_SECONDS", 0.3):
            with self.assertRaisesRegex(RuntimeError, "a job may still be writing to it"):
                copy_file.repack_file(self.file_path)
        self.assertFalse(copy_file.get_partial_path(self.file_path).exists())

    def test_repack_discards_the_copy_when_the_file_changes_meanwhile(
        self,
    ):
        ## a write from another machine sharing the disk changes the file without HDF5 locking out the copy
        write_partial_copy = copy_file._write_partial_copy

        def write_partial_copy_then_touch_the_file(
            *args: typing.Any,
            **kwargs: typing.Any,
        ) -> pathlib.Path:
            partial_path = write_partial_copy(*args, **kwargs)
            os.utime(
                self.file_path,
                ns=(0, self.file_path.stat().st_mtime_ns + 1_000_000_000),
            )
            return partial_path

        with unittest.mock.patch.object(
                copy_file,
                "_write_partial_copy",
                side_effect=write_partial_copy_then_touch_the_file,
        ):
            with self.assertRaisesRegex(RuntimeError, "changed while it was being repacked"):
                copy_file.repack_file(self.file_path)
        self.assertFalse(copy_file.get_partial_path(self.file_path).exists())
        profile = load_datasets.load_dataset(
            self.file_path,
            dataset_name="profiles/density",
        )
        numpy.testing.assert_array_equal(profile.values, numpy.ones(4096))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
