import argparse
from pathlib import Path

import torch
from torch import nn

from gear_nas.backbones import Backbone
from gear_nas.network import EvalNetwork, Genotype


def measure(
    name: str, classes: int, channels: int, cells: int, size: int
) -> tuple[int, int]:
    options = {"classes": classes, "mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)}
    if name in set(Backbone):
        model = Backbone(name).build(**options)
    else:
        model = EvalNetwork(
            genotype=Genotype.load(Path(name)), channels=channels, cells=cells, **options
        )
    model.eval()
    operations = 0

    def count(module: nn.Module, inputs, output) -> None:
        nonlocal operations
        if isinstance(module, nn.Conv2d):
            fan_in = (
                module.in_channels
                // module.groups
                * module.kernel_size[0]
                * module.kernel_size[1]
            )
        else:
            fan_in = module.in_features
        operations += output.numel() * fan_in

    handles = [
        module.register_forward_hook(count)
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for handle in handles:
        handle.remove()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return parameters, operations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "architecture", nargs="+", help="architecture file or built-in backbone name"
    )
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--cells", type=int, default=20)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--classes", type=int, default=10)
    arguments = parser.parse_args()
    for name in arguments.architecture:
        parameters, operations = measure(
            name, arguments.classes, arguments.channels, arguments.cells, arguments.size
        )
        print(
            f"{Path(name).name}: parameters {parameters / 1e6:.3f} M, "
            f"multiply-accumulate operations {operations / 1e6:.0f} M"
        )


if __name__ == "__main__":
    main()
