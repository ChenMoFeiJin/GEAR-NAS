from enum import StrEnum

from torch import nn
from torchvision import models

from gear_nas.nadar import NADAR_A, NADAR_B, HybridNetwork, WideResNet
from gear_nas.robnet import ROBNET_FREE_CIFAR10, RobNet
from gear_nas.supernet import Normalize


class Backbone(StrEnum):
    RESNET18 = "resnet18"
    DENSENET121 = "densenet121"
    ROBNET_FREE = "robnet_free"
    WRN34_10 = "wrn34_10"
    NADAR_A = "nadar_a"
    NADAR_B = "nadar_b"

    def build(
        self, *, classes: int, mean: tuple[float, ...], std: tuple[float, ...]
    ) -> nn.Module:
        stem = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        match self:
            case Backbone.RESNET18:
                net = models.resnet18(num_classes=classes)
                net.conv1 = stem
                net.maxpool = nn.Identity()
            case Backbone.DENSENET121:
                net = models.densenet121(num_classes=classes)
                net.features.conv0 = stem
                net.features.pool0 = nn.Identity()
            case Backbone.ROBNET_FREE:
                net = RobNet(codes=ROBNET_FREE_CIFAR10, classes=classes)
            case Backbone.WRN34_10:
                net = WideResNet(classes=classes)
            case Backbone.NADAR_A:
                net = HybridNetwork(edges=NADAR_A, classes=classes)
            case Backbone.NADAR_B:
                net = HybridNetwork(edges=NADAR_B, classes=classes)
        return nn.Sequential(Normalize(mean=mean, std=std), net)
