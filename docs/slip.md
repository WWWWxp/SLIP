# SLIP scoring protocols

For each dataset split:

1. Encode every utterance and discard padded latent frames.
2. Build a bank of all latent frames in the split.
3. For each source frame, exclude frames from the same utterance and retrieve the exact cosine top 10.
4. Sample one of the ten neighbors with the fixed per-item seed.
5. Apply Slerp at `alpha=0.5`, then decode the entire perturbed sequence.
6. Resample real and decoded speech to 16 kHz.
7. Extract HuBERT Base hidden layer 9 and mean-pool valid frames.
8. Compute Gaussian Fréchet distance with `1e-6` covariance regularization.

The HuBERT checkpoint is pinned to:

```text
facebook/hubert-base-ls960@cbd73bd518689ab98a9370c74165f4875ccd97d5
```

Neighbor search is exact and chunked to limit memory use. Batch and chunk sizes may be adjusted without changing the
metric. Invalid adapter output, insufficient cross-utterance frames, or a missing HuBERT checkpoint stops the run.

## Trajectory and framewise runs

The CLI defaults to computing one Slerp angle for each pair of latent frames, as in the paper.
The input manifest defines the eligible neighbor pools. The repository's SeedTTS-Eval preparation
places English and Mandarin in separate pools, and the CLI computes one Fréchet distance over all prepared items
for each seed.

The paper uses seed `1234` on SeedTTS-Eval and LibriSpeech-PC test-clean. Point the config at the desired benchmark's
prepared target-audio manifest and a fresh output directory:

```bash
slip evaluate configs/my_vae.yaml
```

The run lock records the sampling seed and identifies framewise runs so scores and intermediate results cannot
be mixed with trajectory caches. Select a separate output directory for each benchmark and adapter. Exact historical
scores also depend on the input manifest, VAE checkpoint, and historical sampling implementation. The public
leaderboard contains its own benchmark scores.

To resume a trajectory-level evaluation started with the earlier CLI, use its existing output directory and run:

```bash
slip evaluate configs/my_vae.yaml --interpolation trajectory --seed 1234
```

The Python API retains its trajectory-level default for compatibility. To select the paper settings when calling
`SlipEvaluator` or `evaluate` directly, pass `settings=SlipSettings(interpolation="framewise", seed=1234)`.
