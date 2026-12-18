import pytest
import torch
import yaml
from torch import nn

from src.models.resnet50_binary import build_resnet50_binary
from train_resnet50_baseline import ROOT, load_configs


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_resnet50_binary(0.2, pretrained=False).eval()


def test_output_is_single_logit(model):
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 1)
    assert torch.isfinite(out).all()


def test_head_matches_densenet_design(model):
    assert isinstance(model.fc, nn.Sequential)
    assert isinstance(model.fc[0], nn.Dropout) and model.fc[0].p == 0.2
    assert model.fc[1].in_features == 2048 and model.fc[1].out_features == 1


def test_all_parameters_trainable(model):
    assert all(p.requires_grad for p in model.parameters())
    assert 23_000_000 < sum(p.numel() for p in model.parameters()) < 24_000_000


def test_eval_is_deterministic_and_dropout_active_in_train(model):
    x = torch.randn(2, 3, 224, 224)
    assert torch.equal(model(x), model(x))
    model.train()
    for m in model.modules():  # isolate dropout from batch-norm statistics
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    torch.manual_seed(1)
    a = model(x)
    torch.manual_seed(2)
    b = model(x)
    model.eval()
    assert not torch.equal(a, b)


def test_invalid_dropout_rejected():
    with pytest.raises(ValueError):
        build_resnet50_binary(1.0, pretrained=False)


def test_config_matches_densenet_except_architecture():
    configs = load_configs()
    rn = configs["model"]
    dn = yaml.safe_load((ROOT / "configs/densenet121_baseline_v1.yaml").read_text())
    for section in ("task", "input", "training", "selection", "reproducibility"):
        assert rn[section] == dn[section]
    assert rn["model"]["architecture"] == "resnet50"
    assert {k: v for k, v in rn["model"].items() if k not in ("architecture", "pretrained_weights")} == \
        {k: v for k, v in dn["model"].items() if k != "architecture"}
