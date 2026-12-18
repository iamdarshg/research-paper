# Civilian 3D surface-reconstruction pilot

This supplementary experiment compares fixed probability ensembles on **masked 3D surface reconstruction**, not on CFD, aerodynamic performance, inverse design, or the original paper's diffusion trainer. It adds no evidence for the paper's aerodynamic claims and does not supersede the manuscript's release checks.

## Frozen comparison

The model was trained on three Emmi-Wing-derived geometries (1426, 13766, and 27240) on a 32³ XYZ surface grid. Three seeds (12, 23, 37) were saved at optimizer steps 28, 56, 84, and 112. The fixed ensemble averages voxel probabilities across all 12 snapshots. It does not fit weights or thresholds to either evaluation family. For the single-checkpoint comparisons the reported score is the mean across the three seeds, not the score of their prediction ensemble.

| Evaluation geometry | Mean loss, single 112 | Mean IoU, single 112 | Loss, 12 snapshots | IoU, 12 snapshots |
| --- | ---: | ---: | ---: | ---: |
| Emmi-Wing case 61, in-source | 0.2490 | 0.7565 | 0.3216 | 0.7072 |
| AeroVerse G99, three examples from one family | 1.0331 | 0.4807 | 0.7345 | 0.4865 |
| NASA CRM-HL, one native half-span geometry | 2.7538 | 0.3160 | 1.5226 | 0.3392 |

IoU is intersection over union on masked voxels at probability 0.50. Loss is class-balanced binary cross-entropy plus soft Dice, using the paper metric definitions pinned at 64c368a0bbd7080370b0c32b8c0a8a6636eece41. High-confidence misses count occupied target voxels predicted below 0.05. On the CRM-HL case, this count dropped from 71 to 41; the early-only three-seed ensemble scored 1.5825 loss and 0.3144 IoU. On Emmi case 61 the late-only three-seed ensemble instead scored 0.2357 and 0.7766. These small results do not establish a universal winner. The semispan-vs-full-span and source-raster differences are additional confounds.

The initial sideways G99 numbers in the historical receipts are **not** a transfer baseline. The verified G99 Y-up to Z-up conversion applies the right-handed transform (x, −z, y) before constructing masked inputs. The published CRM-HL surface is evaluated in its native frame and is not mirrored. No reported metric requires CFD labels or assumes a watertight external model.

## Inputs, provenance, and execution

No meshes, archives, volume fields, binary checkpoints or private data are distributed in Git. Run the geometry-only downloader from this folder (Python 3.12+, with `zstandard` for AeroVerse):

```sh
python -m pip install zstandard
python download_pilot_inputs.py --plan
python download_pilot_inputs.py
```

The exact pilot needs approximately 290 MB of uncached transfer: 42 MB for four Emmi STL members (not their full archives), 42 MB for the pinned AeroVerse prefix, and 206 MB for the CRM-HL STL. Use `--only emmi`, `--only aeroverse`, or `--only crm` for one source at a time. The downloader rejects servers that ignore a requested byte range, verifies SHA-256, and reuses existing verified files. It recreates minimal Emmi ZIPs containing only the original `wing.stl`; these are not the full training archives. The snapshot weights are regenerated locally. The evaluation set is absent from this pilot's training; absence from the original paper's training corpus has not been established.

- [Emmi-Wing](https://huggingface.co/datasets/mistralai/Emmi-Wing), revision 883f11a05a0ce9ab7957e295cbd4a03f66d49f06, CC BY-NC 4.0. If fetching manually, put training archives in `emmi-pilot/release-pilot/run_<case>.zip`, and the publisher evaluation scan at `emmi-pilot/run_61.zip`. Only the `wing.stl` member is read by the provided build script; exact member hashes and splits are listed in `emmi-pilot/civilian_wing_condition_labels.json`. No aerodynamic labels are used or shipped.
- [AeroVerse](https://huggingface.co/datasets/fyyqwq/AeroVerse), revision 108b2bcf01d62e7a0fc5b7c9fd47d4cdfe68952e. Use only the conventional civilian G99 turboprop OBJ entries in `aeroversesources/sample_manifest.json`, saved under the listed local names. No other categories are required.
- [HiLiftAeroML](https://huggingface.co/datasets/nvidia/HiLiftAeroML), CC BY 4.0. If fetching manually, put the original published `geo_LHC001_AoA_4` STL at `crmhl.stl`. Its exact hash appears in the CRM-HL receipt. No CFD archive is needed. For the full native STL release, use the [separate five-case streamer](HILIFT_STLS.md).

From `emmi-pilot/`, in an isolated Python environment with NumPy, SciPy, VTK and CPU PyTorch (pilot used Python 3.12, VTK 9.3.1 and PyTorch 2.7.1+cpu):

```sh
python baseline-cpu/test_geometry_frames.py
for case in 1426 13766 27240 61; do python civil-fuselage-pilot/build_batch.py "$case"; done
python baseline-cpu/graft_ablation.py
python baseline-cpu/graft_extend.py
python baseline-cpu/graft_confidence.py
python baseline-cpu/graft_crm_holdout.py
```

Scripts expect their documented local inputs and do not fetch data. The extension verifies the replay against the saved step-28 scores before writing its aligned receipt. Binary checkpoint hashes can depend on the runtime/serialization; the extension records the newly generated hashes and the ensemble verifies those hashes before evaluation. The published baseline receipts serve as comparison records, not as downloads or release approvals. For the optional figures, install Matplotlib and run `baseline-cpu/graft_visual.py`.
