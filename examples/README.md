# Using your own VAE

SLIP loads a VAE through a small adapter and a YAML config. Start from
[`adapter_template.py`](adapter_template.py) and [`../configs/template.yaml`](../configs/template.yaml), then replace
the model-specific loading, encoding, decoding, and length calculations.

## Adapter contract

An adapter provides `info`, `to`, `eval`, `encode`, and `decode`. At the SLIP boundary:

- audio is mono `[B, 1, T]` at `info.sample_rate`;
- continuous latents use `[B, C, T_latent]`;
- decoded audio is mono `[B, 1, T]` at `info.output_sample_rate`;
- `lengths` contains valid samples or frames before batch padding.

Padded latent frames must not enter neighbor search, so the adapter must calculate latent lengths using the model's
actual downsampling rule. The complete interface is documented in [`../docs/adapter.md`](../docs/adapter.md).

## Config fields

```yaml
adapter:
  target: my_vae_adapter.py:MyVAEAdapter
  kwargs:
    checkpoint_path: checkpoints/vae.pt

dataset:
  manifest: data/librispeech-pc-v1/manifest.jsonl

run:
  output_dir: runs/my_vae

runtime:
  device: cuda:0
  encode_batch_size: 8
  feature_batch_size: 8
  neighbor_chunk_size: 256
```

`adapter.target` accepts `file.py:ClassName` or `python.module:ClassName`. Values under `adapter.kwargs` are passed to
the adapter constructor. Batch and chunk fields are optional and use the values shown above by default.

Validate the adapter before a full run:

```bash
slip check-adapter configs/my_vae.yaml
slip evaluate configs/my_vae.yaml
```

## Semantic-VAE example

[`semantic_vae.py`](semantic_vae.py) is a working adapter for the public
[`Semantic-VAE`](https://github.com/ZhikangNiu/Semantic-VAE) implementation. Install the upstream package:

```bash
git clone https://github.com/ZhikangNiu/Semantic-VAE.git
python -m pip install -e Semantic-VAE
```

Download the `semantic_vae_1000k` checkpoint from
[`zkniu/Semantic-VAE`](https://huggingface.co/zkniu/Semantic-VAE) with this layout:

```text
checkpoints/Semantic-VAE/semantic_vae_1000k/
  metainfo.json
  dac/ema_state_dict.pth
```

Then use [`../configs/semantic_vae.yaml`](../configs/semantic_vae.yaml):

```bash
slip check-adapter configs/semantic_vae.yaml
slip evaluate configs/semantic_vae.yaml
slip report runs/semantic_vae/librispeech-pc-v1
```

The example uses the posterior mean, converts `[B, T, C]` latents to `[B, C, T]`, and derives valid lengths from the
Semantic-VAE hop size.
