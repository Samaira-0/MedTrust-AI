"""ImageNet ResNet-50 with a dropout binary classifier returning logits.

Mirrors src/models/densenet121_binary.py: the ImageNet 1000-way head is
replaced by Dropout(p) -> Linear(2048, 1). The model returns raw logits
(no sigmoid); a logit > 0 means the positive class, Effusion_present
(binary_target == 1).
"""

from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

PRETRAINED_WEIGHTS = "ResNet50_Weights.IMAGENET1K_V1"


def build_resnet50_binary(dropout_probability=0.2, pretrained=True):
    if not 0 <= dropout_probability < 1:
        raise ValueError("dropout_probability must be in [0, 1)")
    # IMAGENET1K_V1 is the original torchvision ResNet-50 recipe, the closest
    # analogue of DenseNet121_Weights.IMAGENET1K_V1 used by the baseline.
    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_probability),
        nn.Linear(model.fc.in_features, 1),
    )
    # Full fine-tuning, as for DenseNet-121: every parameter is trainable.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return model
