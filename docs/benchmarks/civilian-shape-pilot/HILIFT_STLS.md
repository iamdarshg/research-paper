# HiLiftAeroML: native STL-only stream

The adjacent `hilift_stl_index.json` records every native STL path (by geometry and angle), byte size and published SHA-256 from the pinned [NVIDIA HiLiftAeroML release](https://huggingface.co/datasets/nvidia/HiLiftAeroML/tree/bbec30bcfc6103309c1375c5228b3ad0a586bfaf). Credit: NVIDIA, Cadence Design Systems and Boeing, CC BY 4.0. No STEP, CFD or derived voxel files are downloaded. This is an input utility, not evidence that the full set was transferred or used for model training.

From this directory, with Python 3.11 or newer:

```sh
# Print exact bytes for the full epoch and the largest window; no transfer.
python stream_hilift_stls.py

# Geometry-only epoch: preview one case per byte-identical mesh.
python stream_hilift_stls.py --unique

# Keep one explicit mesh (up to five explicit --case options).
python stream_hilift_stls.py --case geo_LHC001_AoA_4 --get

# Full epoch: replace the example consumer with your synchronous training step.
# It receives the local native STL files as trailing command-line arguments.
python stream_hilift_stls.py --consume python my_geometry_consumer.py
```

Use `--case` for a small smoke test before running a full epoch. The caller can also use `open_windows(load_index(), scratch_dir, window=5)` from Python to keep a model and optimizer alive across windows. Read/process each tuple inside the context before advancing; previous meshes are deleted when advancing, and remaining meshes are deleted on exit or normal exceptions. Each uncached full pass transfers the complete STL byte total again; the window limit bounds local scratch space, not network transfer. Hard process termination can leave a stale `hilift-window-*` directory.

The 1,800 case paths total 367,769,805,710 bytes. They resolve to 180 distinct STL hashes totaling 36,776,980,571 bytes; use `--unique` for geometry-only use, not to collapse distinct angle conditions in a flow experiment.

The catalog is not a split. For experiments, retain the publisher's geometry-level split and pass only cases belonging to the intended partition; angles of a geometry are not independent families. `index_release.py` regenerates the catalog from the pinned publisher tree without fetching meshes.

## Fetch each mesh only once for repeated training

Use this path for multiple epochs instead of streaming raw STLs on every pass.
The cache requires NumPy and VTK. It stores the normalized native-coordinate
**3D binary surface** (32 × 32 × 32), not raw triangles, original measurement
scale or CFD fields. A record takes 4,128 bytes including its integrity checksum.
All 180 distinct meshes take 743,040 bytes of record payload plus filesystem
overhead. The one-time HiLift source transfer is still up to 36.8 GB. Peak raw
scratch is one STL; the raw input is removed even when conversion fails normally.

```sh
# No downloads
python cache_hilift_xyz.py --all-unique --plan

# Small test first; the second run reuses the verified XYZ record.
python cache_hilift_xyz.py --case geo_LHC001_AoA_4
python cache_hilift_xyz.py --case geo_LHC001_AoA_4

# Explicit one-time conversion for all distinct meshes
python cache_hilift_xyz.py --all-unique
```

For training, select the intended split from the source manifest, map each
case's published hash to its cache path with `record_path(cache, sha256,
STL_RECIPE, SHAPE)`, and use `read_record(path, SHAPE)`. No network is needed
in the training loop. Angle aliases share the same shape record; retain separate
case metadata for any later aerodynamic work. The cache identity includes the
source hash, geometry recipe and dimensions; a new resolution needs a new
conversion. The binary format is also reusable for independently prepared
Emmi and civilian AeroVerse XYZ grids with their own recipe IDs.
