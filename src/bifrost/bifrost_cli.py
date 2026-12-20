## { SCRIPT

##
## === DEPENDENCIES
##

## stdlib
import pathlib
import typing

## personal (remote)
from huginn import (
    cmd_args,
    manage_cli,
    manage_log,
)

## local
from bifrost import (
    axis_types,
    copy_file,
    inspect_file,
)

##
## === INPUT VALUE TYPES
##


class InputValueTypes(cmd_args.InputValueTypes):
    """The basic input value types, plus a decimal number for axis ranges."""
    DECIMAL: typing.ClassVar[cmd_args.InputValueType] = cmd_args.InputValueType(
        placeholder_name="decimal",
        convert_fn=float,
    )


##
## === FORMAT
##


def format_bytes(
    num_bytes: int,
) -> str:
    """Return `num_bytes` in the largest unit that keeps the number at 1 or above, such as `1.2 GB`."""
    size_units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    unit_index = 0
    while (size >= 1024.0) and (unit_index < len(size_units) - 1):
        size /= 1024.0
        unit_index += 1
    formatted_size = f"{size:.1f} {size_units[unit_index]}"
    return formatted_size


def format_number(
    value: float | None,
) -> str:
    """Return a value summary number in short scientific form, or `none` when there is no value."""
    if value is None:
        formatted_value = "none"
    else:
        formatted_value = f"{value:.4g}"
    return formatted_value


def _format_axis_lengths(
    *,
    axis_names: tuple[str, ...],
    shape: tuple[int, ...],
) -> str:
    axes_text = ", ".join(f"{_axis_name} {_length}" for _axis_name, _length in zip(axis_names, shape))
    return f"({axes_text})"


def _format_chunks(
    dataset_summary: inspect_file.DatasetSummary,
) -> str:
    chunk_shape_text = " x ".join(str(_length) for _length in dataset_summary.chunk_shape)
    return chunk_shape_text


def _format_filled_percent(
    *,
    num_filled_entries: int,
    num_entries: int,
) -> str:
    if num_entries == 0:
        filled_text = "no entries yet"
    else:
        filled_percent = 100.0 * num_filled_entries / num_entries
        filled_text = f"{filled_percent:.0f}% filled"
    return filled_text


def _format_axis_summary(
    axis_summary: inspect_file.AxisSummary,
) -> str:
    if axis_summary.length == 0:
        values_text = "no values yet"
    elif axis_summary.value_names is not None:
        values_text = f"{axis_summary.length} values: {', '.join(axis_summary.value_names)}"
    else:
        values_text = (
            f"{axis_summary.length} values, {format_number(axis_summary.minimum)} to"
            f" {format_number(axis_summary.maximum)}"
        )
    return f"{values_text}, {axis_summary.units}"


def _format_unused_space(
    file_summary: inspect_file.FileSummary,
) -> str:
    unused_text = f"about {format_bytes(file_summary.unused_bytes)}"
    repack_is_worthwhile = inspect_file.check_repack_is_worthwhile(file_summary)
    if repack_is_worthwhile:
        advice_text = "`bifrost repack` reclaims it"
    else:
        advice_text = "too little to be worth repacking"
    return f"{unused_text}; {advice_text}"


def _format_chunk_advice(
    file_summary: inspect_file.FileSummary,
) -> str:
    names_with_small_chunks = file_summary.names_with_small_chunks
    if len(names_with_small_chunks) == 0:
        advice_text = "suit the chunk target"
    elif len(names_with_small_chunks) == 1:
        advice_text = f"`{names_with_small_chunks[0]}` is stored in small chunks; `bifrost repack` re-chunks it"
    else:
        advice_text = (
            f"`{names_with_small_chunks[0]}` and {len(names_with_small_chunks) - 1} others are stored in small chunks;"
            " `bifrost repack` re-chunks them"
        )
    return advice_text


##
## === ASK
##


def _ask_path_if_missing(
    path: pathlib.Path | None,
    *,
    question: str,
) -> pathlib.Path:
    if path is None:
        resolved_path = pathlib.Path(
            manage_log.ask(
                question,
                input_value_type=InputValueTypes.PATH,
            ),
        )
    else:
        resolved_path = path
    return resolved_path


def _ask_names_if_missing(
    names: list[str],
) -> list[str]:
    if len(names) == 0:
        answer = str(
            manage_log.ask(
                "which datasets or groups? (separate them with spaces)",
                input_value_type=InputValueTypes.TEXT,
            ),
        )
        resolved_names = answer.split()
    else:
        resolved_names = names
    return resolved_names


def _ask_axis_ranges_if_missing(
    *,
    axis: str | None,
    minimum: float | None,
    maximum: float | None,
) -> dict[str, axis_types.AxisRange]:
    if axis is None:
        range_is_wanted = bool(
            manage_log.ask(
                "cut along an axis?",
                input_value_type=InputValueTypes.YES_OR_NO,
            ),
        )
    else:
        range_is_wanted = True
    if range_is_wanted:
        axis_name = _ask_text_if_missing(
            axis,
            question="which axis?",
        )
        axis_range = axis_types.AxisRange(
            minimum=_ask_decimal_if_missing(
                minimum,
                question="from which value? (included)",
            ),
            maximum=_ask_decimal_if_missing(
                maximum,
                question="up to which value? (included)",
            ),
        )
        axis_ranges = {axis_name: axis_range}
    else:
        axis_ranges = {}
    return axis_ranges


def _ask_text_if_missing(
    text: str | None,
    *,
    question: str,
) -> str:
    if text is None:
        resolved_text = str(
            manage_log.ask(
                question,
                input_value_type=InputValueTypes.TEXT,
            ),
        )
    else:
        resolved_text = text
    return resolved_text


def _ask_decimal_if_missing(
    value: float | None,
    *,
    question: str,
) -> float:
    if value is None:
        resolved_value = float(
            manage_log.ask(
                question,
                input_value_type=InputValueTypes.DECIMAL,
            ),
        )
    else:
        resolved_value = value
    return resolved_value


##
## === CMDS
##


def inspect(
    *,
    file_path: pathlib.Path | None,
    dataset_name: str | None,
) -> None:
    """Show a whole file at a glance, or one dataset in detail."""
    file_path = _ask_path_if_missing(
        file_path,
        question="which bifrost file?",
    )
    if dataset_name is None:
        _show_file_summary(file_path)
    else:
        _show_dataset_detail(
            file_path,
            dataset_name=dataset_name,
        )


def _show_file_summary(
    file_path: pathlib.Path,
) -> None:
    manage_log.log_task(f"reading {file_path}")
    file_summary = inspect_file.get_file_summary(file_path)
    manage_log.log_outcome(
        "file",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={
            "size": format_bytes(file_summary.file_size_bytes),
            "unused": _format_unused_space(file_summary),
            "chunks": _format_chunk_advice(file_summary),
            **file_summary.file_attributes,
        },
    )
    manage_log.log_outcome(
        f"{len(file_summary.axis_summaries)} axes",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={
            _axis_summary.name: _format_axis_summary(_axis_summary)
            for _axis_summary in file_summary.axis_summaries
        },
    )
    manage_log.log_outcome(
        f"{len(file_summary.dataset_summaries)} datasets",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={
            _dataset_summary.name: (
                f"{_format_axis_lengths(axis_names=_dataset_summary.axis_names, shape=_dataset_summary.shape,)},"
                f" {_dataset_summary.units}, "
                f"{_format_filled_percent(num_filled_entries=_dataset_summary.num_filled_entries, num_entries=_dataset_summary.num_entries,)}"
            )
            for _dataset_summary in file_summary.dataset_summaries
        },
    )


def _show_dataset_detail(
    file_path: pathlib.Path,
    *,
    dataset_name: str,
) -> None:
    manage_log.log_task(f"reading `{dataset_name}` from {file_path}")
    dataset_detail = inspect_file.get_dataset_detail(
        file_path,
        dataset_name=dataset_name,
    )
    dataset_summary = dataset_detail.dataset_summary
    metadata_items = {
        "units": dataset_detail.metadata.units,
        "latex label": dataset_detail.metadata.latex_label,
    }
    if dataset_detail.metadata.description is not None:
        metadata_items["description"] = dataset_detail.metadata.description
    manage_log.log_outcome(
        dataset_name,
        status=manage_log.OutcomeStatus.SUCCESS,
        items={
            "axes":
            _format_axis_lengths(
                axis_names=dataset_summary.axis_names,
                shape=dataset_summary.shape,
            ),
            **metadata_items,
            "filled":
            _format_filled_percent(
                num_filled_entries=dataset_summary.num_filled_entries,
                num_entries=dataset_summary.num_entries,
            ),
            "minimum":
            format_number(dataset_detail.minimum),
            "maximum":
            format_number(dataset_detail.maximum),
            "mean":
            format_number(dataset_detail.mean),
            "median":
            format_number(dataset_detail.median),
            "chunks":
            _format_chunks(dataset_summary),
        },
    )
    manage_log.log_outcome(
        "coverage along each axis",
        status=manage_log.OutcomeStatus.SUCCESS,
        items={
            _axis_coverage.axis_name: _format_axis_coverage(_axis_coverage)
            for _axis_coverage in dataset_detail.axis_coverages
        },
    )


def _format_axis_coverage(
    axis_coverage: inspect_file.AxisCoverage,
) -> str:
    filled_text = f"{axis_coverage.num_filled_entries} of {axis_coverage.length} filled"
    if len(axis_coverage.gap_ranges) == 0:
        coverage_text = filled_text
    else:
        gap_text = ", ".join(
            f"{format_number(_start)} to {format_number(_stop)}" for _start, _stop in axis_coverage.gap_ranges
        )
        coverage_text = f"{filled_text}; gaps {gap_text}"
    return coverage_text


def extract(
    *,
    file_path: pathlib.Path | None,
    output_path: pathlib.Path | None,
    names: list[str],
    axis: str | None,
    minimum: float | None,
    maximum: float | None,
) -> None:
    """Write a new file holding only the chosen datasets, and the axes they use, optionally cut along one axis."""
    file_path = _ask_path_if_missing(
        file_path,
        question="which bifrost file?",
    )
    names = _ask_names_if_missing(names)
    axis_ranges = _ask_axis_ranges_if_missing(
        axis=axis,
        minimum=minimum,
        maximum=maximum,
    )
    output_path = _ask_path_if_missing(
        output_path,
        question="where should the new file go?",
    )
    manage_log.log_task(f"extracting {names} from {file_path}")
    run_is_dry = manage_cli.get_built_in_params().dry_run
    if run_is_dry:
        manage_log.log_outcome(
            f"would write {output_path}",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
    else:
        copy_file.extract_datasets(
            file_path,
            output_path=output_path,
            names=names,
            axis_ranges=axis_ranges,
        )
        manage_log.log_outcome(
            "wrote the new file",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={
                "path": output_path,
                "size": format_bytes(output_path.stat().st_size),
            },
        )


def repack(
    *,
    file_path: pathlib.Path | None,
) -> None:
    """Rewrite a file to reclaim the space left inside it by removed data."""
    file_path = _ask_path_if_missing(
        file_path,
        question="which bifrost file?",
    )
    manage_log.log_task(f"repacking {file_path}")
    file_summary = inspect_file.get_file_summary(file_path)
    run_is_dry = manage_cli.get_built_in_params().dry_run
    if run_is_dry:
        manage_log.log_outcome(
            f"would reclaim up to {format_bytes(file_summary.unused_bytes)} of {format_bytes(file_summary.file_size_bytes)}",
            status=manage_log.OutcomeStatus.SKIPPED,
        )
    else:
        repack_result = copy_file.repack_file(file_path)
        manage_log.log_outcome(
            "repacked the file",
            status=manage_log.OutcomeStatus.SUCCESS,
            items={
                "before": format_bytes(repack_result.old_size_bytes),
                "after": format_bytes(repack_result.new_size_bytes),
            },
        )


##
## === TOOL
##

COMMAND_LINE_TOOL = manage_cli.CommandLineTool(
    name="bifrost",
    description="look inside bifrost files, extract parts of them, and reclaim unused space",
    cmd_groups=[
        manage_cli.CommandGroup(
            title="Look",
            cmds=[
                manage_cli.Command(
                    name="inspect",
                    description="show a whole file at a glance, or one dataset in detail",
                    fn=inspect,
                    args=[
                        cmd_args.PositionalArgument(
                            param_name="file_path",
                            description="the bifrost file; asked for if left out",
                            input_value_type=InputValueTypes.PATH,
                            allowed_num_input_values=cmd_args.AllowedNumInputValues.ZERO_OR_ONE,
                        ),
                        cmd_args.PositionalArgument(
                            param_name="dataset_name",
                            description="a dataset to show in detail; the whole file if left out",
                            input_value_type=InputValueTypes.TEXT,
                            allowed_num_input_values=cmd_args.AllowedNumInputValues.ZERO_OR_ONE,
                        ),
                    ],
                ),
            ],
        ),
        manage_cli.CommandGroup(
            title="Copy",
            cmds=[
                manage_cli.Command(
                    name="extract",
                    description=
                    "write a new file holding only the chosen datasets; asks for anything left out",
                    fn=extract,
                    args=[
                        cmd_args.PositionalArgument(
                            param_name="file_path",
                            description="the bifrost file to extract from",
                            input_value_type=InputValueTypes.PATH,
                            allowed_num_input_values=cmd_args.AllowedNumInputValues.ZERO_OR_ONE,
                        ),
                        cmd_args.PositionalArgument(
                            param_name="output_path",
                            description="where to write the new file; must not exist yet",
                            input_value_type=InputValueTypes.PATH,
                            allowed_num_input_values=cmd_args.AllowedNumInputValues.ZERO_OR_ONE,
                        ),
                        cmd_args.NamedArgument(
                            long_arg_name="names",
                            description="the datasets or groups to take",
                            input_value_type=InputValueTypes.TEXT,
                            allowed_num_input_values=cmd_args.AllowedNumInputValues.ZERO_OR_MORE,
                            default_value=[],
                        ),
                        cmd_args.NamedArgument(
                            long_arg_name="axis",
                            description="an axis to cut along",
                            input_value_type=InputValueTypes.TEXT,
                        ),
                        cmd_args.NamedArgument(
                            long_arg_name="minimum",
                            description="the first value of the axis to keep (included)",
                            input_value_type=InputValueTypes.DECIMAL,
                        ),
                        cmd_args.NamedArgument(
                            long_arg_name="maximum",
                            description="the last value of the axis to keep (included)",
                            input_value_type=InputValueTypes.DECIMAL,
                        ),
                    ],
                ),
                manage_cli.Command(
                    name="repack",
                    description="rewrite a file to reclaim the space left by removed data",
                    fn=repack,
                    args=[
                        cmd_args.PositionalArgument(
                            param_name="file_path",
                            description="the bifrost file to repack",
                            input_value_type=InputValueTypes.PATH,
                            allowed_num_input_values=cmd_args.AllowedNumInputValues.ZERO_OR_ONE,
                        ),
                    ],
                ),
            ],
        ),
    ],
)

##
## === PROGRAM MAIN
##


def main() -> None:
    log_file_path = manage_log.get_home_log_file_path(tool_name=COMMAND_LINE_TOOL.name)
    manage_log.set_log_file_path(log_file_path=log_file_path)
    try:
        manage_cli.run_cli(command_line_tool=COMMAND_LINE_TOOL)
    except (
            FileExistsError,
            FileNotFoundError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
    ) as error:
        manage_log.exit_with_error(str(error))


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
