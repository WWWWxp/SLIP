import torch

from slip_audio.core.neighbors import sample_topk_frame_neighbors


def test_top1_neighbors_always_come_from_another_utterance() -> None:
    first = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    second = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
    result = sample_topk_frame_neighbors(
        [first, second],
        item_ids=["first", "second"],
        split="test",
        top_k=1,
        device="cpu",
    )
    torch.testing.assert_close(result[0], second)
    torch.testing.assert_close(result[1], first)


def test_topk_sampling_is_deterministic_for_item_ids() -> None:
    values = [torch.randn(1, 3, 4, generator=torch.Generator().manual_seed(seed)) for seed in range(4)]
    kwargs = {"item_ids": ["a", "b", "c", "d"], "split": "en", "top_k": 3, "seed": 1234, "device": "cpu"}
    first = sample_topk_frame_neighbors(values, **kwargs)
    second = sample_topk_frame_neighbors(values, **kwargs)
    for left, right in zip(first, second):
        torch.testing.assert_close(left, right)


def test_streamed_bank_matches_unbounded_bank_without_ties() -> None:
    generator = torch.Generator().manual_seed(99)
    values = [torch.randn(1, 4, 5, generator=generator) for _ in range(4)]
    kwargs = {
        "item_ids": ["a", "b", "c", "d"],
        "split": "test",
        "top_k": 3,
        "seed": 7,
        "chunk_size": 2,
        "device": "cpu",
    }
    unbounded = sample_topk_frame_neighbors(values, bank_chunk_size=10_000, **kwargs)
    streamed = sample_topk_frame_neighbors(values, bank_chunk_size=4, **kwargs)
    for left, right in zip(unbounded, streamed):
        torch.testing.assert_close(left, right)
