"""The ResNet pipeline reuses the frozen DenseNet data path and never touches test."""

import pandas as pd
import pytest
from torchvision import transforms as T

import train_densenet121_baseline as dn
from evaluate_resnet50_shifts import ShiftedValidationDataset
from train_resnet50_baseline import load_configs


@pytest.fixture(scope="module")
def manifest():
    return dn.load_manifest()


def test_manifest_frozen(manifest):
    assert len(manifest) == 19326
    assert manifest["split"].value_counts().to_dict() == {"train": 12384, "test": 3864, "val": 3078}


def test_training_dataset_refuses_test(manifest):
    with pytest.raises(ValueError):
        dn.CohortDataset(manifest[manifest["split"].eq("test")], "test", None)


def test_shift_dataset_refuses_non_validation(manifest):
    with pytest.raises(ValueError):
        ShiftedValidationDataset(manifest[manifest["split"].eq("test")].head(5), {}, None, "/nonexistent")
    with pytest.raises(ValueError):
        ShiftedValidationDataset(manifest[manifest["split"].eq("train")].head(5), {}, None, "/nonexistent")


def test_pipelines_identical_to_densenet():
    pipelines = dn.build_pipelines(load_configs())
    assert [type(t) for t in pipelines["train"].transforms] == [
        T.RandomAffine, T.Grayscale, T.ToTensor, T.Normalize]
    assert [type(t) for t in pipelines["val"].transforms] == [T.Grayscale, T.ToTensor, T.Normalize]
    assert pipelines["val"].transforms[2].mean == [0.485, 0.456, 0.406]
    assert pipelines["val"].transforms[2].std == [0.229, 0.224, 0.225]


def test_class_mapping(manifest):
    positive = manifest["Finding Labels"].str.split("|").apply(lambda labels: "Effusion" in labels)
    assert (manifest["binary_target"].eq(1) == positive).all()
