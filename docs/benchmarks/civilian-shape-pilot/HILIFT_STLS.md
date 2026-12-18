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
