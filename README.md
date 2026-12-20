# HDF5DataManager (`bifrost`; the Rainbow Bridge)

`bifrost` stores simulation measurements in HDF5 files that both Python and Julia can read. A file holds named axes, such as `time_snapshots` or `k`, and named datasets, such as `spectra/kinetic_energy`, where each dimension of a dataset lies along one axis. Every axis and dataset carries its units and a LaTeX label, and entries not yet measured are stored as gaps, so a file can be filled in one snapshot at a time. The axes are standard HDF5 dimension scales, so tools such as `xarray` find the axis of each dimension without `bifrost`.

## Getting set up

```bash
cd Asgard/sindri/submodules/bifrost
uv sync
```

## Usage

From Python, build a file with `manage_file`, `manage_axes` and `manage_datasets`, describing each axis and dataset with a `metadata_types.Metadata`, then read it back with `load_datasets`, optionally choosing single values or ranges along each axis. Requested axis values match the stored ones to within float round-off, so a time computed as `0.1 * 3` finds the snapshot at `0.3`.

The `bifrost` command looks inside a file and copies parts of it:

```bash
bifrost inspect <file>                  # axes, datasets, how full each dataset is, and unused space
bifrost inspect <file> <dataset>        # value summary and which axis entries are still gaps
bifrost extract <file> <output>         # copy chosen datasets into a new file, optionally cut along an axis
bifrost repack <file>                   # reclaim the space left by removed data
```

A command asks for anything it needs that was left off the command line. Pass `-h` to any command for usage details.

## Sharing a file between processes

Write each file from one process at a time. Reading while a job writes is fine:

- On the same machine, HDF5 locks the file while it is open, so a read and a write each wait up to 60 s for the other to close it.
- On a cluster filesystem shared between machines, such as Lustre mounted with `localflock`, the lock reaches only processes on the same node. A read from a login node can then catch a write from a compute node halfway and raise an HDF5 error; the stored data is unaffected and reading again is safe.
- `bifrost repack` waits until the file has gone 2 s unwritten, and refuses a file that changed while it was being copied. Still, repack a file only once no job writes to it.

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
