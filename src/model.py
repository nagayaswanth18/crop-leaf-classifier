import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


def build_model(num_classes: int = 3) -> nn.Module:
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)

    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features=in_features, out_features=num_classes)

    return model


if __name__ == "__main__":
    model = build_model(num_classes=3)
    dummy_batch = torch.randn(32, 3, 224, 224)
    outputs = model(dummy_batch)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Output shape:", outputs.shape)
    print(f"Total params: {total_params:,} | Trainable params: {trainable_params:,}")