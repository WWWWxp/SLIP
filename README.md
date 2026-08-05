# SLIP

SLIP evaluates the local smoothness of continuous speech-VAE latent spaces. It perturbs latent frames toward nearby
frames from other utterances, decodes the perturbed latents, and compares the result with real speech. The final score
is a Fréchet distance; lower is better.

## Leaderboard

All scores use cross-utterance frame-level top-10 retrieval, trajectory-level Slerp at `alpha=0.5`, and HuBERT Base
layer 9. Lower is better. Frame rates are measured from a one-second input; rounding can differ from the theoretical
rate of the encoder.

| VAE | Frame rate (Hz) | Latent dim | SeedTTS-Eval | LibriSpeech-PC |
| --- | ---: | ---: | ---: | ---: |
| [DAC](https://github.com/facebookresearch/dacvae/tree/main/dacvae) | 25 | 128 | 0.9569 | 1.0049 |
| [LongCat Wav-VAE](https://github.com/meituan-longcat/LongCat-AudioDiT) | 12 | 64 | 0.8613 | 1.0146 |
| Mel-VAE | 43 | 40 | 0.3554 | 0.3372 |
| [MingTok-Audio](https://github.com/inclusionAI/Ming-UniAudio) | 50 | 64 | 0.5758 | 0.5641 |
| [Semantic-VAE (1000k)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 64 | 0.2231 | 0.1911 |
| [Semantic-VAE (600k)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 64 | 0.2247 | 0.1926 |
| [Semantic-VAE (dim 16)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 16 | **0.2025** | **0.1778** |
| [Semantic-VAE (dim 64)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 64 | 0.6803 | 0.7222 |
| [Stable Audio Open VAE](https://github.com/Stability-AI/stable-audio-tools) | 21 | 64 | 0.7796 | 0.9137 |
| [VoxCPM AudioVAE](https://github.com/OpenBMB/VoxCPM) | 25 | 64 | 0.7023 | 0.9020 |
| Wave-VAE | 21 | 64 | 0.5762 | 0.6281 |

SeedTTS-Eval contains 3,108 evaluated utterances and LibriSpeech-PC contains 1,127. Exact values and source links are
available in [`leaderboard.csv`](leaderboard.csv).

## Installation

```bash
conda create -n slip python=3.10 -y
conda activate slip
python -m pip install -e ".[datasets]"
```

Install a CUDA-enabled PyTorch build before running a full evaluation.

## Data

Prepare an extracted [SeedTTS-Eval](https://github.com/BytedanceSpeech/seed-tts-eval) dataset:

```bash
slip datasets prepare-seedtts \
  --source data/seedtts_testset \
  --output data/seedtts-eval-v1
```

Or download [LibriSpeech-PC](https://huggingface.co/datasets/AudioLLMs/librispeech_test_clean):

```bash
slip datasets download-librispeech-pc \
  --output data/librispeech-pc-v1
```

## Evaluation

Connect a VAE through an adapter, point a YAML config to the adapter and dataset manifest, then run:

```bash
slip check-adapter configs/my_vae.yaml
slip evaluate configs/my_vae.yaml
slip report runs/my_vae
```

See [`examples/README.md`](examples/README.md) for the adapter template, config fields, and a complete Semantic-VAE
example. Interrupted evaluations can be resumed by running the same command again.

## Metric

SLIP uses exact cross-utterance cosine top-10 retrieval, deterministic neighbor sampling, trajectory-level Slerp at
`alpha=0.5`, and HuBERT Base layer 9 features. The fixed settings are listed in
[`docs/slip.md`](docs/slip.md).

<!--
## Acknowledgements

Thanks to [Making-rFID-Predictive-of-Diffusion-gFID](https://github.com/tongdaxu/Making-rFID-Predictive-of-Diffusion-gFID)
-->

## Development

```bash
python -m pip install -e ".[datasets,dev]"
python -m pytest -q
ruff check src tests examples
```
