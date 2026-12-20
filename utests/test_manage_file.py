## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

## third-party
import h5py

## local
from bifrost import layout_rules, manage_file

##
## === TEST SUITE
##


class TestManageFile_Create(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_new_file_states_layout_version(
        self,
    ):
        manage_file.create_file(
            self.file_path,
            description="a test run",
        )
        file_attributes = manage_file.load_file_attributes(self.file_path)
        self.assertEqual(file_attributes["bifrost_layout"], layout_rules.LAYOUT_VERSION)
        self.assertEqual(
            file_attributes["chunk_target_bytes"],
            layout_rules.DEFAULT_CHUNK_SIZING.target_bytes,
        )
        self.assertEqual(file_attributes["description"], "a test run")

    def test_existing_file_is_not_replaced(
        self,
    ):
        manage_file.create_file(self.file_path)
        with self.assertRaises(FileExistsError):
            manage_file.create_file(self.file_path)

    def test_foreign_hdf5_file_is_refused(
        self,
    ):
        with h5py.File(self.file_path, "w") as h5_file:
            h5_file.create_dataset("values", data=[1.0, 2.0])
        with self.assertRaises(ValueError):
            manage_file.load_file_attributes(self.file_path)


class TestManageFile_Open(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        manage_file.create_file(self.file_path)

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def _start_reader_holding_the_file(
        self,
        *,
        hold_seconds: float,
    ) -> subprocess.Popen[str]:
        ## a separate process, since HDF5 locks a file against other processes only
        reader_code = (
            "import sys, time, h5py\n"
            "h5_file = h5py.File(sys.argv[1], 'r')\n"
            "print('open', flush=True)\n"
            "time.sleep(float(sys.argv[2]))\n"
            "h5_file.close()\n"
        )
        reader_process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                reader_code,
                str(self.file_path),
                str(hold_seconds),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        if reader_process.stdout is None:
            self.fail("the reader process has no stdout.")
        self.assertEqual(reader_process.stdout.readline().strip(), "open")
        return reader_process

    def test_write_waits_for_a_reader_to_close_the_file(
        self,
    ):
        reader_process = self._start_reader_holding_the_file(hold_seconds=0.5)
        manage_file.add_file_attributes(
            self.file_path,
            attributes={"mach": 5.0},
        )
        reader_process.wait()
        self.assertEqual(manage_file.load_file_attributes(self.file_path)["mach"], 5.0)

    def test_write_gives_up_on_a_reader_that_keeps_the_file_open(
        self,
    ):
        reader_process = self._start_reader_holding_the_file(hold_seconds=30.0)
        try:
            with unittest.mock.patch.object(manage_file, "LOCK_WAIT_SECONDS", 0.2):
                with self.assertRaisesRegex(BlockingIOError, "another process has .* open"):
                    manage_file.add_file_attributes(
                        self.file_path,
                        attributes={"mach": 5.0},
                    )
        finally:
            reader_process.kill()
            reader_process.wait()


class TestManageFile_Attributes(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        manage_file.create_file(self.file_path)

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def test_typed_attributes_round_trip(
        self,
    ):
        manage_file.add_file_attributes(
            self.file_path,
            attributes={
                "mach": 5.0,
                "num_cells": 256,
                "sim_params_toml": "[driving]\nmach = 5.0\n",
            },
        )
        file_attributes = manage_file.load_file_attributes(self.file_path)
        self.assertEqual(file_attributes["mach"], 5.0)
        self.assertEqual(file_attributes["num_cells"], 256)
        self.assertEqual(file_attributes["sim_params_toml"], "[driving]\nmach = 5.0\n")

    def test_replacing_needs_overwrite(
        self,
    ):
        manage_file.add_file_attributes(
            self.file_path,
            attributes={"mach": 5.0},
        )
        with self.assertRaises(ValueError):
            manage_file.add_file_attributes(
                self.file_path,
                attributes={"mach": 2.0},
            )
        manage_file.add_file_attributes(
            self.file_path,
            attributes={"mach": 2.0},
            overwrite=True,
        )
        self.assertEqual(manage_file.load_file_attributes(self.file_path)["mach"], 2.0)

    def test_reserved_attributes_cannot_be_replaced(
        self,
    ):
        for attribute_name in ("bifrost_layout", "chunk_target_bytes"):
            with self.subTest(attribute_name=attribute_name):
                with self.assertRaises(ValueError):
                    manage_file.add_file_attributes(
                        self.file_path,
                        attributes={attribute_name: 2},
                        overwrite=True,
                    )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
