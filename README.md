# HDF5DataManager (`bifrost`; the rainbow bridge)

`bifrost` is a library that builds a workflow around HDF5 (a compact binary format), in which your datasets are stored together inside a single file that `bifrost` creates and manages. Datasets can be added, removed or filled in, and any dataset, or any part of a dataset, can be read without reading the rest of the file. The library also provides scripts to inspect and interact with a file.

## Getting set up

```bash
git clone git@github.com:AstroKriel/HDF5DataManager.git
cd HDF5DataManager
uv sync
```

## Command line

```bash
bifrost inspect <file>              # axes, datasets, how full each dataset is, and unused space
bifrost inspect <file> <dataset>    # value summary and which entries are still gaps
bifrost extract <file> <output>     # copy chosen datasets into a new file, optionally cut along an axis
bifrost repack <file>               # reclaim space left by removed data, and re-chunk the file
```

A command asks for anything it needs that was left off the command line. Pass `-h` to any command for usage details.

## Sharing a file

Write each file from one process at a time. On one machine, a read and a write wait for each other. On a filesystem shared between machines, a read during a write on another machine can raise an HDF5 error; reading again is safe. Repack a file only once nothing writes to it.

## License

This project is licensed under the MIT License; see the [LICENSE.md](./LICENSE.md) file for details.
