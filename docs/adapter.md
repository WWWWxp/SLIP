# VAE adapter

An adapter isolates model-specific code from SLIP:

```python
class MyVAEAdapter:
    @property
    def info(self) -> VAEInfo: ...
    def to(self, device): ...
    def eval(self): ...
    def encode(self, audio: AudioBatch) -> LatentBatch: ...
    def decode(self, latents: LatentBatch) -> AudioBatch: ...
```

Requirements:

- input audio is mono `[B, 1, T]` at `info.sample_rate`;
- continuous latents are `[B, C, T_latent]`;
- every `lengths` value excludes batch padding;
- decoded audio is `[B, 1, T]` at `info.output_sample_rate`;
- scaling, normalization, and posterior sampling stay inside the adapter;
- outputs must be finite and the requested checkpoint/encode mode must be reported in `VAEInfo`.

Use `examples/adapter_template.py` as the template, then run:

```bash
slip check-adapter configs/my_vae.yaml
```

SLIP stops on invalid shapes, lengths, or non-finite tensors; it does not infer model-specific behavior.
