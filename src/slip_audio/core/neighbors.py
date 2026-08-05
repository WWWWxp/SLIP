from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch
import torch.nn.functional as F


def _item_seed(base_seed: int, split: str, item_id: str) -> int:
    digest = hashlib.sha256(f"{split}\0{item_id}".encode("utf-8")).digest()
    return (int(base_seed) + int.from_bytes(digest[:8], "big")) % (2**63 - 1)


def sample_topk_frame_neighbors(
    latents: Sequence[torch.Tensor],
    *,
    item_ids: Sequence[str],
    split: str,
    top_k: int = 10,
    seed: int = 1234,
    chunk_size: int = 256,
    bank_chunk_size: int = 32768,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """Return one sampled top-k cross-utterance neighbor for every latent frame.

    Each input tensor must have shape [1, C, T]. Search is exact cosine search in
    the native latent space. Frames owned by the query utterance are excluded.
    """

    if len(latents) != len(item_ids):
        raise ValueError("latents and item_ids must have the same length.")
    if len(latents) < 2:
        raise ValueError("At least two utterances are required for cross-utterance neighbor search.")
    if top_k <= 0 or chunk_size <= 0 or bank_chunk_size <= 0:
        raise ValueError("top_k, query chunk size, and bank chunk size must be positive.")

    if any(value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] <= 0 for value in latents):
        shapes = [tuple(value.shape) for value in latents]
        raise ValueError(f"All latents must have shape [1, C, T] with T > 0; got {shapes}.")
    channels = {int(value.shape[1]) for value in latents}
    if len(channels) != 1:
        raise ValueError("All latents must share one channel dimension.")
    device = torch.device(device)
    bank_parts = []
    owner_parts = []
    for owner, latent in enumerate(latents):
        if latent.ndim != 3 or latent.shape[0] != 1 or latent.shape[-1] <= 0:
            raise ValueError(f"Invalid latent shape for item {item_ids[owner]!r}: {tuple(latent.shape)}.")
        frames = latent[0].transpose(0, 1).to(device=device, dtype=torch.float32).contiguous()
        bank_parts.append(frames)
        owner_parts.append(torch.full((frames.shape[0],), owner, device=device, dtype=torch.long))

    frame_bank = torch.cat(bank_parts, dim=0)
    owners = torch.cat(owner_parts, dim=0)
    normalized_bank = F.normalize(frame_bank, p=2, dim=1)
    outputs = []

    for owner, (item_id, latent) in enumerate(zip(item_ids, latents)):
        eligible = int((owners != owner).sum().item())
        if eligible < top_k:
            raise ValueError(
                f"Not enough cross-utterance frames for item {item_id!r}: eligible={eligible}, top_k={top_k}."
            )
        source_frames = latent[0].transpose(0, 1).to(device=device, dtype=torch.float32).contiguous()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_item_seed(seed, split, str(item_id)))
        selected_chunks = []
        for start in range(0, source_frames.shape[0], chunk_size):
            query = F.normalize(source_frames[start : start + chunk_size], p=2, dim=1)
            best_values = torch.empty((query.shape[0], 0), device=device, dtype=query.dtype)
            best_indices = torch.empty((query.shape[0], 0), device=device, dtype=torch.long)
            for bank_start in range(0, frame_bank.shape[0], bank_chunk_size):
                bank_end = min(bank_start + bank_chunk_size, frame_bank.shape[0])
                similarities = query @ normalized_bank[bank_start:bank_end].transpose(0, 1)
                similarities[:, owners[bank_start:bank_end] == owner] = -float("inf")
                local_k = min(top_k, bank_end - bank_start)
                local_values, local_indices = torch.topk(similarities, k=local_k, dim=1, sorted=True)
                local_indices = local_indices + bank_start
                candidate_values = torch.cat([best_values, local_values], dim=1)
                candidate_indices = torch.cat([best_indices, local_indices], dim=1)
                keep_k = min(top_k, candidate_values.shape[1])
                best_values, positions = torch.topk(candidate_values, k=keep_k, dim=1, sorted=True)
                best_indices = torch.gather(candidate_indices, dim=1, index=positions)
            topk_values, topk_indices = best_values, best_indices
            if bool(torch.isneginf(topk_values[:, -1]).any()):
                raise RuntimeError(f"Masked frames entered top-k results for item {item_id!r}.")
            sampled_rank = torch.randint(
                0,
                top_k,
                (topk_indices.shape[0],),
                generator=generator,
                device="cpu",
            )
            rows = torch.arange(topk_indices.shape[0], device=device)
            chosen = topk_indices[rows, sampled_rank.to(device)]
            selected_chunks.append(frame_bank[chosen])
        neighbors = torch.cat(selected_chunks, dim=0).transpose(0, 1).unsqueeze(0).cpu().contiguous()
        outputs.append(neighbors)
    return outputs
