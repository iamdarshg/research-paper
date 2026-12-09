# First positive generation result, and its measured limit

2026-12-09, ~07:05 IST. Checkpoint: `fastrun-arm`, epoch 1,601.

## What works

Arm-count conditioning. The label is the dominant rotational harmonic of each training shape's planform, computed from the target itself (`build_arm_labels.py`); counts are 884 six-arm, 425 four, 299 two, 191 three of 1,966. Preregistered steering test (`test_steering.py`, criteria written before sampling):

| criterion | required | @858 epochs |
|---|---|---|
| diagonal accuracy | >= 50 % | **61.1 %** (chance 25 %) |
| each requested class is the row argmax | 4 of 4 | **4 of 4** |
| median occupancy in corpus range | 1.0–3.5 % | passed |

Visually (`fastrun-arm/steering-741.png`) the 6-arm request produces unmistakable six-lobe rosettes.

## What does not work, measured at epoch 1,601

| property | corpus | arm-conditioned samples |
|---|---|---|
| single connected component | **100 %** | **15 %** (3 of 20) |
| component counts observed | always 1 | 1,4,6,7,8,9,12 |
| median occupancy | 1.05–3.45 % | **0.69 %** (below range) |

So the conditioner steers the *layout class* while the sampler still emits loose fragments, and adding conditioning pulled density back below the corpus band that the unconditional run had reached (0.59 % there, in-band).

## Interpretation, stated with its uncertainty

The generator's failure to produce one connected body has survived: guidance sweeps, threshold sweeps, latent rescaling, ensemble averaging, a smoothness regulariser (which produced filaments), longer training, and now layout conditioning. Each was tested and refuted individually. What remains untested is a loss that acts on the *binarised volume*, and that was priced out at ~370x the cost of a training step on this GPU.

This is the honest state of the generator: **steerable layout class — demonstrated; connected aircraft-like airframes — not demonstrated.**

## Steering result over training (same preregistered test, three checkpoints)

| epochs | diagonal accuracy | all rows argmax | median occupancy in 1.0-3.5 % |
|---|---|---|---|
| 292 | 52.6 % | no | yes (1.22 %) |
| 858 | **61.1 %** | **yes** | yes |
| 2,001 | **73.7 %** | no | **no (0.95 %)** |

The accuracy of layout steering keeps rising, but at 2,001 epochs one row stops being the argmax and the median occupancy drops below the corpus band. So the current verdict is **FAIL on the full preregistered test**, with the strongest single result (73.7 % vs 25 % chance) coming from the same run that misses two other criteria.

This is exactly the kind of result that is easy to over-report: quoting "73.7 % steering accuracy" without the matching occupancy failure would be misleading. The summary line for the paper must be the pair.

## What a manuscript can and cannot say today

Can say: the pipeline defect (disabled guidance), the speed defect (bf16 fallback), the invalid augmentation, and a measured steering effect on layout class, with a preregistered test and an explicit statement that connectivity is unresolved.

Cannot say: that the system produces aircraft-like structures, or that a CFD-informed evaluation of generated airframes is possible, because no generated airframe has yet passed the connectivity criterion that real corpus members meet 100 % of the time.