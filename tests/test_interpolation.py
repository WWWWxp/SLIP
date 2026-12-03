import torch
import torch.nn.functional as F

from slip_audio.core.interpolation import slerp


def test_slerp_uses_one_angle_for_the_full_trajectory() -> None:
    source = torch.tensor([[[1.0, 0.2], [0.1, 1.0]]])
    neighbor = torch.tensor([[[0.3, -0.4], [1.2, 0.5]]])
    actual = slerp(source, neighbor, alpha=0.5)

    left = F.normalize(source.flatten(1), dim=1)
    right = F.normalize(neighbor.flatten(1), dim=1)
    theta = torch.acos((left * right).sum(dim=1)).view(-1, 1, 1)
    expected = torch.sin(0.5 * theta) / torch.sin(theta) * (source + neighbor)
    torch.testing.assert_close(actual, expected)


def test_slerp_handles_parallel_vectors() -> None:
    source = torch.ones(1, 2, 3)
    actual = slerp(source, source * 2, alpha=0.25)
    torch.testing.assert_close(actual, source * 1.25)


def test_framewise_slerp_uses_distinct_angles_and_original_norms() -> None:
    source = torch.tensor([[[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    neighbor = torch.tensor([[[0.0, 2.0, 4.0], [3.0, 0.0, 2.0]]])
    actual = slerp(source, neighbor, alpha=0.5, mode="framewise")
    root_two = 2**0.5
    expected = torch.tensor([[[2 / root_two, 1.5, 2.0], [3 / root_two, 0.0, 1.0]]])
    torch.testing.assert_close(actual, expected)
