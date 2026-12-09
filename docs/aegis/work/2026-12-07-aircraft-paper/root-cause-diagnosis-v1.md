# Root-cause diagnosis: why the pilot samples are not aircraft

Lead-authored diagnostic for the 2026-12-08 pilot. `standing`: diagnosis, not a new experiment. No model, dataset or checkpoint was modified.

## Evidence chain

1. **Pinned inputs unchanged.** Prior, VAE and normalization still match their preflight digests.
2. **Decoding is correct.** The trainer itself binarizes with `logits > 0`, so the pilot's threshold matches production.
3. **The decoder is healthy.** Decoding 10 real training latents through the *same* decoder returns 1.18–3.81 % occupancy (mean 2.07 %), against the reported corpus occupancy of about 1.7–2.1 %. Decoding 5 real validation latents gives 0.41–2.01 %. So the decoder and the `mu`/`sd` whitening round-trip correctly.
4. **The generated latents are the anomaly.** Pilot outputs occupy 0.067 %, 0.189 % and 0.072 %: **10–30× sparser than real data decoded the same way**.
5. **Noise dominates the output.** Changing only the noise seed moves occupancy from **5 to 847** voxels. No seed tried produced a plausible silhouette.
6. **The issue is the prior, not the threshold.** A threshold that produced aircraft would have to add ~100× more occupancy to generated shapes while leaving real shapes at ~2 %, which is the opposite of what a fixed binarization can do.

## Where the paper now stands on this

The negative result is real and stays. The diagnosis adds a *mechanism hypothesis*, not a fix:

- The trained prior (`diff_s0.pt`, epoch 3000, v-prediction, EMA) samples latents far outside the region where the decoder produces dense bodies. This is consistent with a prior that never learned the global occupancy level, or that drifted during the post-hoc continuation.
- The previous run's own log records the 534-epoch OOM caused by an in-VRAM EMA copy. The current prior was produced after that crash by a continuation pass. EMA ramp resets and the `EMA.n` checkpointing defect noted by an earlier reviewer are plausible contributing causes.

## What the model or dataset improvement would have to be

The user's requirement is "improve the model or dataset". The diagnosis says the model, not the dataset:

- **Dataset:** corpus latents decode correctly through the same decoder, so sit at the intended occupancy. There is no evidence the dataset is wrong.
- **Model:** a retrain that (a) fits the global occupancy level, (b) checkpoints the EMA step counter, (c) validates against *decoded occupancy of validation latents*, and (d) uses CPU-side EMA to avoid the 8 GiB OOM, is the minimal correction.

## Retraining feasibility on this host

- GPU: RTX 4060 Laptop, 8 GiB VRAM, CUDA available (`torch.cuda.is_available() == True`).
- Cost: ~6.2 s per epoch × 3,000 epochs ≈ 5.2 h per seed at the current batch size; the training history shows this rate from the actual run.
- Constraints: shared machine; a long GPU job competes with interactive apps and must run with a VRAM ceiling and resumable checkpoints.
- This diagnosis does not decide whether to spend those hours. That is a user scheduling call, and the paper currently states no positive result regardless.

## Acceptance test for any retrain

Preregistered, before training starts:

1. Decoded occupancy of generated samples within the corpus range, for at least 5 noise seeds per regime.
2. A structural score (hull fill and number of components) no worse than the validation latent distribution.
3. EMA counter persisted and restored across a simulated resume.
4. No improvement judged from loss alone.

These are recorded here so a retrain cannot be tuned to a preferred picture after the fact.