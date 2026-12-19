import torch

from cs_aualign_vit.training.au_class_prototypes import (
    compute_class_au_loss,
    refresh_source_au_prototypes,
)


def au_metadata(values):
    batch = len(values)
    return {
        "au": torch.tensor(values, dtype=torch.float32)[:, None].expand(batch, 12),
        "mask": torch.ones(batch, 49, 12),
        "au_valid": torch.ones(batch, 12, dtype=torch.bool),
        "landmark_valid": torch.ones(batch, dtype=torch.bool),
    }


class NativeModel(torch.nn.Module):
    def forward_source_native_tokens(self, images):
        return images


class SourceLoader:
    dataset = range(2)

    def __iter__(self):
        images = torch.stack((torch.full((49, 768), 2.0), torch.full((49, 768), 4.0)))
        yield images, torch.tensor([0, 0]), au_metadata([1.0, 0.5]), ["s0", "s1"]


def test_weighted_source_bank_and_trusted_target_loss():
    model = NativeModel()
    model.train()
    bank = refresh_source_au_prototypes(
        model, SourceLoader(), "cpu", num_classes=2, tau_mask=1.0,
        n_eff_min=1.0, epsilon=1e-8, epsilon_weight=1e-8, epoch=0, step=0,
    )
    assert model.training
    assert bank["prototypes"].shape == (2, 12, 768)
    assert torch.allclose(bank["prototypes"][0, 0], torch.full((768,), 8 / 3))
    assert torch.allclose(bank["n_eff"][0], torch.full((12,), 1.8))
    assert torch.allclose(bank["mean_weights"][0], torch.full((12,), 0.75))
    assert bank["valid"][0].all() and not bank["valid"][1].any()

    target = torch.stack((torch.full((49, 768), 3.0), torch.full((49, 768), 100.0))).requires_grad_()
    loss, metrics = compute_class_au_loss(
        target, au_metadata([1.0, 1.0]), torch.tensor([0, 1]),
        torch.tensor([True, False]), bank, tau_mask=1.0,
        q_c=torch.ones(12), epsilon=1e-8,
    )
    assert torch.allclose(loss, torch.tensor(768 / 9), atol=1e-4)
    assert metrics["pair_count"] == 12
    assert metrics["class_contribution"] == [1.0, 0.0]
    loss.backward()
    assert target.grad[0].abs().sum() > 0
    assert target.grad[1].abs().sum() == 0

    empty_target = torch.ones(1, 49, 768, requires_grad=True)
    empty_loss, empty_metrics = compute_class_au_loss(
        empty_target, au_metadata([1.0]), torch.tensor([1]),
        torch.tensor([True]), bank, tau_mask=1.0,
        q_c=torch.ones(12), epsilon=1e-8,
    )
    assert empty_loss == 0 and empty_metrics["pair_count"] == 0
    empty_loss.backward()
    assert torch.count_nonzero(empty_target.grad) == 0
