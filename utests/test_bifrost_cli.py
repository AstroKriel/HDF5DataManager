## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import contextlib
import io
import pathlib
import tempfile
import unittest

## third-party
import numpy

## personal (remote)
from huginn import manage_cli, manage_log

## local
import build_test_files
from bifrost import (
    axis_types,
    bifrost_cli,
    manage_axes,
    manage_datasets,
    metadata_types,
)

##
## === TEST SUITE
##


class TestBifrostCli_Format(unittest.TestCase):

    def test_bytes_use_the_largest_fitting_unit(
        self,
    ):
        self.assertEqual(bifrost_cli.format_bytes(512), "512.0 B")
        self.assertEqual(bifrost_cli.format_bytes(3 * 1024**2), "3.0 MB")

    def test_missing_number_reads_none(
        self,
    ):
        self.assertEqual(bifrost_cli.format_number(None), "none")


class TestBifrostCli_Commands(unittest.TestCase):

    def setUp(
        self,
    ):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = pathlib.Path(self.temp_dir.name) / "run.h5"
        self.output_path = pathlib.Path(self.temp_dir.name) / "part.h5"
        build_test_files.create_spectrum_file(self.file_path)
        build_test_files.fill_one_snapshot(
            self.file_path,
            time_value=1.0,
        )
        manage_log.set_log_file_path(log_file_path=None)

    def tearDown(
        self,
    ):
        self.temp_dir.cleanup()

    def _run(
        self,
        argv: list[str],
    ) -> str:
        output_stream = io.StringIO()
        with contextlib.redirect_stderr(output_stream):
            manage_cli.run_cli(
                command_line_tool=bifrost_cli.COMMAND_LINE_TOOL,
                argv=argv,
            )
        return output_stream.getvalue()

    def test_inspect_lists_the_datasets(
        self,
    ):
        output = self._run(["inspect", str(self.file_path)])
        self.assertIn(build_test_files.SPECTRUM_NAME, output)
        self.assertIn("33% filled", output)

    def test_inspect_shows_coverage_of_one_dataset(
        self,
    ):
        output = self._run(["inspect", str(self.file_path), build_test_files.SPECTRUM_NAME])
        self.assertIn("1 of 3 filled", output)
        self.assertNotIn("description", output)

    def test_inspect_names_values_and_empty_axes(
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
        manage_datasets.add_dataset(
            self.file_path,
            dataset_name="time_series/energy",
            axis_names=("time", ),
            metadata=metadata_types.Metadata(
                units="code",
                latex_label="E",
            ),
        )
        output = self._run(["inspect", str(self.file_path)])
        self.assertIn("2 values: plm, ppm", output)
        self.assertIn("no values yet", output)
        self.assertIn("no entries yet", output)
        self.assertIn("too little to be worth repacking", output)

    def test_extract_with_every_answer_given_asks_nothing(
        self,
    ):
        self._run(
            [
                "extract",
                str(self.file_path),
                str(self.output_path),
                "--names",
                "spectra",
                "--axis",
                "time_snapshots",
                "--minimum",
                "1",
                "--maximum",
                "2",
            ],
        )
        self.assertEqual(
            manage_datasets.get_dataset_names(self.output_path),
            [build_test_files.SPECTRUM_NAME],
        )

    def test_dry_run_writes_nothing(
        self,
    ):
        self._run(
            [
                "--dry-run",
                "extract",
                str(self.file_path),
                str(self.output_path),
                "--names",
                "spectra",
                "--axis",
                "time_snapshots",
                "--minimum",
                "1",
                "--maximum",
                "2",
            ],
        )
        self.assertFalse(self.output_path.exists())


class TestBifrostCli_Groups(unittest.TestCase):

    def test_every_cmd_is_in_a_group(
        self,
    ) -> None:
        listed_cmds = bifrost_cli.COMMAND_LINE_TOOL.all_cmds
        module_values: list[object] = list(vars(bifrost_cli).values())
        for value in module_values:
            if isinstance(value, manage_cli.Command):
                self.assertIn(value, listed_cmds, value.name)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
