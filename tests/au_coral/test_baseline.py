import torch

from au_coral.training.losses import coral, shuffle_vectors


def test_batch_hash_preserves_order_and_id_boundaries():
    from au_coral.training.engine import batch_hash

    assert batch_hash(["a", "b"]) == batch_hash(["a", "b"])
    assert batch_hash(["a", "b"]) != batch_hash(["b", "a"])
    assert batch_hash(["ab", "c"]) != batch_hash(["a", "bc"])
    assert len(batch_hash(["a", "b"])) == 64


def test_package_imports_do_not_depend_on_other_baseline():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src" / "au_coral"
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(not name.name.startswith("cs_aualign_vit") for name in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("cs_aualign_vit")


def test_local_split_and_metrics_contracts():
    from au_coral.data.splits import stratified_split_indices
    from au_coral.training.metrics import metrics_from_confusion

    samples = [{"sample_id": f"{label}:{i}", "label": label}
               for label in range(7) for i in range(10)]
    training, validation = stratified_split_indices(samples, .1, 42)
    assert len(training) == 63 and len(validation) == 7
    assert set(training).isdisjoint(validation)
    assert (training, validation) == stratified_split_indices(samples, .1, 42)
    metrics = metrics_from_confusion(torch.diag(torch.tensor([2, 3, 1, 4, 2, 1, 5])))
    assert metrics["accuracy"] == 1. and metrics["macro_f1"] == 1.


def test_coral_invariance_and_gradients():
    x = torch.randn(5, 8, requires_grad=True)
    y = torch.randn(4, 8, requires_grad=True)
    torch.testing.assert_close(coral(x, x), torch.tensor(0.))
    torch.testing.assert_close(coral(x, x.flip(0)), torch.tensor(0.), atol=1e-7, rtol=0)
    coral(x, y).backward()
    assert x.grad.abs().sum() > 0 and y.grad.abs().sum() > 0


def test_shuffle_keeps_whole_vectors_and_validity_groups():
    p = torch.arange(72).reshape(6, 12).float()
    valid = torch.ones_like(p, dtype=torch.bool)
    valid[3:, 4:] = False
    p[~valid] = 0
    result, _, eligible = shuffle_vectors(p, valid, torch.Generator().manual_seed(42))
    assert eligible == 6
    assert (result[~valid] == 0).all()
    for start in (0, 3):
        assert sorted(map(tuple, result[start:start + 3].tolist())) == sorted(
            map(tuple, p[start:start + 3].tolist()))


def test_swin_equivalence_missing_au_and_query_gradient():
    from au_coral.models.au_coral import AUCoral
    from au_coral.models.source import build_swin_t

    torch.manual_seed(42)
    source = build_swin_t(weights=None).eval()
    model = AUCoral(source, hidden_dim=8).eval()
    images = torch.randn(2, 3, 32, 32)
    scores = torch.rand(2, 12)
    valid = torch.ones(2, 12, dtype=torch.bool)
    torch.testing.assert_close(model(images, scores, valid)["logits"], source(images)[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    model(images, scores, valid)["logits"].square().sum().backward()
    assert model.output.weight.grad.abs().sum() > 0
    assert model.queries.grad.abs().sum() == 0
    optimizer.step()
    optimizer.zero_grad()
    missing = model(images, scores, torch.zeros_like(valid))
    torch.testing.assert_close(missing["z"], missing["g"])
    real = model(images, scores, valid)
    zero = model(images, torch.zeros_like(scores), valid)
    torch.testing.assert_close(real["attention"], zero["attention"])
