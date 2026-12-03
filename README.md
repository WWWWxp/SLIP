# SLIP: A Training-Free Probe of Speech VAE Latent Spaces for Downstream Intelligibility


SLIP (Speech Latent Interpolation Probe) is a training-free metric for ranking continuous speech VAEs before downstream
generator training. It interpolates each latent frame toward a nearby frame from another utterance, decodes the
perturbed latents, and computes a Fréchet distance between the decoded and reference speech in a frozen speech
feature space. Lower scores indicate closer feature distributions.

## Leaderboard

The leaderboard reports the public benchmark scores. The paper reports framewise Slerp scores for its own set of
eleven candidates. Lower is better.

| VAE | Frame rate (Hz) | Latent dim | SeedTTS-Eval | LibriSpeech-PC test-clean |
| --- | ---: | ---: | ---: | ---: |
| [Semantic-VAE (dim 16)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 16 | **0.2025** | **0.1778** |
| [KVAE-Audio](https://github.com/kandinskylab/kvae-audio) | 50 | 64 | 0.2066 | 0.2428 |
| [Semantic-VAE (1000k)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 64 | 0.2231 | 0.1911 |
| [Semantic-VAE (600k)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 64 | 0.2247 | 0.1926 |
| [MMAudio-16k](https://github.com/hkchengrex/MMAudio) | 31.25 | 20 | 0.4800 | 0.5842 |
| [LTX-2 Audio](https://github.com/Lightricks/LTX-2) | 25 | 128 | 0.4835 | 0.4644 |
| [Ming-Omni 12.5Hz](https://github.com/inclusionAI/Ming-omni-tts) | 12.5 | 64 | 0.4912 | 0.8372 |
| [MingTok-Audio](https://github.com/inclusionAI/Ming-UniAudio) | 50 | 64 | 0.5758 | 0.5641 |
| [Semantic-VAE (dim 64)](https://github.com/ZhikangNiu/Semantic-VAE) | 40 | 64 | 0.6803 | 0.7222 |
| [VoxCPM AudioVAE](https://github.com/OpenBMB/VoxCPM) | 25 | 64 | 0.7023 | 0.9020 |
| [AudioLDM2](https://github.com/haoheliu/AudioLDM2) | 25 | 128 | 0.7103 | 0.8175 |
| [Stable Audio Open VAE](https://github.com/Stability-AI/stable-audio-tools) | 21 | 64 | 0.7796 | 0.9137 |
| [OmniVAE](https://github.com/OpenMOSS/OmniVAE) | 50 | 128 | 0.7902 | 0.7891 |
| [LongCat Wav-VAE](https://github.com/meituan-longcat/LongCat-AudioDiT) | 12 | 64 | 0.8613 | 1.0146 |
| [HunyuanVideo-Foley](https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley) | 50 | 128 | 0.9315 | 0.9386 |
| [DAC](https://github.com/facebookresearch/dacvae/tree/main/dacvae) | 25 | 128 | 0.9569 | 1.0049 |
| [SAME-L](https://github.com/Stability-AI/stable-audio-3) | 10.77 | 256 | 1.0894 | 1.2404 |
| [SAME-S](https://github.com/Stability-AI/stable-audio-3) | 10.77 | 256 | 1.5220 | 1.7352 |
| [AudioLDM](https://github.com/haoheliu/AudioLDM) | 25 | 128 | 1.8676 | 2.2150 |

SeedTTS-Eval contains 3,108 evaluated utterances. LibriSpeech-PC test-clean contains the 1,127 target utterances from
the [F5-TTS cross-sentence evaluation list](https://github.com/SWivid/F5-TTS/blob/main/data/librispeech_pc_test_clean_cross_sentence.lst).
Exact values and model links are available in [`leaderboard.csv`](leaderboard.csv).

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

Or prepare LibriSpeech-PC test-clean. The target set follows the
[F5-TTS cross-sentence list](https://github.com/SWivid/F5-TTS/blob/main/data/librispeech_pc_test_clean_cross_sentence.lst),
with audio obtained from [AudioLLMs/librispeech_test_clean](https://huggingface.co/datasets/AudioLLMs/librispeech_test_clean):

```bash
slip datasets download-librispeech-pc \
  --output data/librispeech-pc-v1
```

## Evaluation

Connect a VAE through an adapter, point a YAML config to the adapter and dataset manifest, then run. By default,
the CLI uses the paper settings: framewise Slerp and sampling seed `1234`.

```bash
slip check-adapter configs/my_vae.yaml
slip evaluate configs/my_vae.yaml
slip report runs/my_vae
```

See [`examples/README.md`](examples/README.md) for the adapter template, config fields, and a complete Semantic-VAE
example. Interrupted framewise evaluations can be resumed by running the same command again. To resume a run
created by the earlier trajectory-level CLI, use `slip evaluate configs/my_vae.yaml --interpolation trajectory --seed 1234`.

## Metric

The paper uses framewise Slerp with sampling seed `1234`. See [`docs/slip.md`](docs/slip.md) for the run setup
and the trajectory-level mode used by the earlier CLI.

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
