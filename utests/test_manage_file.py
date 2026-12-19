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
