# Architecture experiment H3: residual-prediction head (registered before running)

**Registered 2026-12-09, before any H3 training began.** Written so the experiment cannot be redefined after seeing results.

## Defect

`UNet3d.forward` (frozen `gd/ldm.py`, lines 281-292) feeds the noisy latent `z` through `inp` and never adds it back to the output. The network's only route from `z` to the prediction is through the 6^3 bottleneck, after a stride-2 downsample. For a residual quantity this is wasteful: at small t, `v ≈ -z0` and `z ≈ z0`, so the correct answer is nearly `-z` itself.

Measured consequence: generated samples have 7-12 disconnected components against 1 for real designs, no hub, arm harmonic 2 instead of 6. The deficit is in *coherence*, exactly what a missing identity path degrades.

## Change

A `ResidualUNet3d` subclass adds one zero-initialised `Conv3d(96, 96, 1)` from `z` to the output. It is a strict identity at initialisation (verified: identical outputs, +9,312 parameters = 0.11 %). The patch is applied only in the retrain driver; the frozen module on disk is untouched.

## Pre-registered success criteria

Evaluated on held-out seeds 9001-9003, `w=4`, with `gd.descriptors` medians over the same 9 samples used for the earlier comparison:

| criterion | baseline (240-epoch frozen UNet) | pass |
|---|---|---|
| n_comp3d (median) | 9 | <= 4 |
| hub_r (median) | 1.41 | >= 10 |
| n_arms (median) | 2 | 6 |
| sym_score (median) | 0.064 | >= 0.20 |

All four must hold. A single improved number is reported but does not pass.

## Controlled comparison

Both arms: 20 minutes each, same corpus, same seed, same batch size, same schedule, `w=4` at evaluation. Arm A resumes the frozen-architecture 240-epoch checkpoint; arm B starts a residual-head model from scratch under identical conditions. Training from 240 epochs with a different architecture is not possible (weights do not line up), so arm B is a fresh run and its epoch count is reported honestly, not equated.

Methodological note: arm B sees 20 minutes of training where the reference prior saw 3,000 epochs. If the residual head at 20 minutes already beats the frozen UNet at 240 epochs on the four criteria, that is a strong result; if both are weak, the experiment is inconclusive for budget reasons and must be reported as such rather than as a refutation.

## What would falsify the hypothesis

If, at matched or better eval settings, the residual head's component count stays >= 8 and its hub radius stays < 3, the missing identity path is not the main cause and the ranked explanation moves to the VAE latent's failure to carry connectivity (next diagnostic: decode-space check of the latent interpolation between two real shapes).