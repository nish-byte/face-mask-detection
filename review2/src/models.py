import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 2


def get_alexnet():
    """
    Create AlexNet for binary face-mask classification.
    """

    model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)

    # Replace final classifier layer
    model.classifier[6] = nn.Linear(
        model.classifier[6].in_features,
        NUM_CLASSES
    )

    return model


def get_vgg16():
    """
    Create VGG16 for binary face-mask classification.
    """

    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)

    # Replace final classifier layer
    model.classifier[6] = nn.Linear(
        model.classifier[6].in_features,
        NUM_CLASSES
    )

    return model


def get_googlenet():
    """
    Create GoogLeNet for binary face-mask classification.
    """

    model = models.googlenet(
        weights=models.GoogLeNet_Weights.DEFAULT,
        aux_logits=True
    )

    # Main classifier
    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    # Auxiliary classifier
    if model.aux1 is not None:
        model.aux1.fc2 = nn.Linear(
            model.aux1.fc2.in_features,
            NUM_CLASSES
        )

    if model.aux2 is not None:
        model.aux2.fc2 = nn.Linear(
            model.aux2.fc2.in_features,
            NUM_CLASSES
        )

    return model


def get_resnet50():
    """
    Create ResNet50 for binary face-mask classification.
    """

    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    return model


def get_mobilenet_v2():
    """
    Create MobileNetV2 for binary face-mask classification.
    """

    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )

    return model
