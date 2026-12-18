# Civilian procedural loft / CFD validation experiment

CFD evaluation was added before the procedural geometry test. This branch is a
sandbox for **public civilian reference wings**, not the full aircraft trainer,
not a new aerodynamic solver, and not a payload or drag optimization routine.

## CFD reference and averages

`cfd_validation.py` verifies SHA-256 of the original archives and STL, reads
native XYZ supports and solver pressure/velocity tensors with the restricted
tensor reader, and records a zero-error identity control. The headline
outputs are `CL`, `CD`, and per-case `CD_over_CL` where `CL > 1e-6`;
zero/negative lift is not scored as positive-lift efficiency. Regime means
weight each case equally and show each metric's valid count. Ambient pressure
is an altitude/boundary-condition **input**, not a prediction target.
Native local pressure and velocity are retained only as field diagnostics.
Their unweighted sample means are not time means or physical volume averages.
No verified cases specify altitude or supply same-case ordered residuals or
force histories. Missing ambient pressure and altitude bands remain null;
do not infer them from speed or Mach. `temporal_average` accepts ordered same-case sample sequences
for later evaluation, but does not certify convergence.

`compare_cfd_paths.py` accepts separate voxel and procedural field predictions
on the **same known held-out native mesh**, insisting on identical case,
geometry SHA, ordered coordinate SHA and operating conditions. Supply a JSON per predictor with an `identity` object (case, geometry SHA,
coordinate SHA, condition) and `coefficients` with predicted `CL` and `CD`.
The validator derives `CD_over_CL`. Optionally pass an NPZ plus its sibling
JSON with `xyz`, `pressure_pa`, and `velocity_mps` for field diagnostics.
No field predictions were produced by the geometry models in this experiment.
An inferred/procedurally changed shape cannot inherit its source CFD values.
For CFD on any new surface, obtain a verified solver-ready mesh, matching field
and convergence records, and documented flight conditions first.

## Procedural geometry replay

`section_loft.py` uses native position + section curves, no voxel input.
It lofts between five observed contour stations on the already-used Emmi
publisher evaluation wing and scores against four hidden contour stations.
It reports straight interpolation alongside PCHIP to avoid assuming smoothing
wins. A normalized open display patch is available locally via `--preview`;
the patch is deliberately not a solid or a solver-ready geometry. This is a
representation check, not an independent aircraft-family generalization test.
A head-to-head voxel comparison needs the same observed surface samples;
the earlier voxel experiment had a different observation mask.

Install NumPy, SciPy and VTK, then run with original publisher ZIPs in
`inputs/` (case IDs and hashes in `civilian_reference_cases.json`):

```sh
python -m unittest test_cfd_validation.py test_section_loft.py
python cfd_validation.py --archives inputs --output cfd_reference_replay.json
python section_loft.py --archives inputs --output loft_reference_replay.json
```

Source/reference data: [Emmi-Wing](https://huggingface.co/datasets/mistralai/Emmi-Wing),
CC BY-NC 4.0. This branch contains code and compact derived evaluation receipts,
not raw source meshes, field arrays or a solver package.
