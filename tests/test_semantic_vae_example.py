import torch

from examples.semantic_vae import _ceil_div_lengths


def test_semantic_vae_latent_lengths_use_400_sample_hop() -> None:
    lengths = torch.tensor([16000, 16199, 16200])
    assert _ceil_div_lengths(lengths, 400).tolist() == [40, 41, 41]
