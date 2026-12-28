"""
VGG16 Transfer Learning Model
Review 2 - Face Mask Detection

This is a separate VGG16 architecture.
It does not modify the existing models.py file.
"""

import torch
from torch import nn
from torchvision import models


NUM_CLASSES = 2


def get_vgg16_transfer():
    """
    Build VGG16 with pretrained ImageNet features
    and a smaller classifier for Mask / No Mask.
    """

    model = models.vgg16(
        weights=models.VGG16_Weights.DEFAULT
    )

    # Freeze the pretrained convolutional feature extractor.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Replace VGG16's large original classifier with a smaller head.
    model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(512, NUM_CLASSES)
    )

    return model


if __name__ == "__main__":
    model = get_vgg16_transfer()

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("VGG16 Transfer Learning Model")
    print("-" * 40)
    print("Architecture: VGG16")
    print("Pretrained weights: ImageNet")
    print("Frozen feature extractor: Yes")
    print("Output classes:", NUM_CLASSES)
    print("Trainable parameters:", f"{trainable_parameters:,}")
    print("Total parameters:", f"{total_parameters:,}")
    print("Model created successfully!")