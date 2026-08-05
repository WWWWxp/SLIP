# SLIP

For each dataset split:

1. Encode every utterance and discard padded latent frames.
2. Build a bank of all latent frames in the split.
3. For each source frame, exclude frames from the same utterance and retrieve the exact cosine top 10.
4. Sample one of the ten neighbors with the fixed per-item seed.
5. Apply one Slerp angle to the full latent trajectory at `alpha=0.5`, then decode it.
6. Resample real and decoded speech to 16 kHz.
7. Extract HuBERT Base hidden layer 9 and mean-pool valid frames.
8. Compute Gaussian Fréchet distance with `1e-6` covariance regularization.

The HuBERT checkpoint is pinned to:

```text
facebook/hubert-base-ls960@cbd73bd518689ab98a9370c74165f4875ccd97d5
```

Neighbor search is exact and chunked to limit memory use. Batch and chunk sizes may be adjusted without changing the
metric. Invalid adapter output, insufficient cross-utterance frames, or a missing HuBERT checkpoint stops the run.
