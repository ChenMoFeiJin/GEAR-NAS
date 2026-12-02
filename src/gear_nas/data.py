import pickle
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

MEAN_STD = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "tinyimagenet": ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)),
}


class DatasetName(StrEnum):
    CIFAR10 = "cifar10"
    CIFAR100 = "cifar100"
    TINYIMAGENET = "tinyimagenet"

    @property
    def classes(self) -> int:
        return {"cifar10": 10, "cifar100": 100, "tinyimagenet": 200}[
            self.value
        ]

    @property
    def size(self) -> int:
        return 64 if self is DatasetName.TINYIMAGENET else 32


class ImageSet:
    def __init__(self, *, images: Tensor, labels: Tensor) -> None:
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return self.labels.shape[0]

    def subset(self, index: Tensor) -> "ImageSet":
        return ImageSet(images=self.images[index], labels=self.labels[index])

    def to(self, device: torch.device) -> "ImageSet":
        return ImageSet(
            images=self.images.to(device), labels=self.labels.to(device)
        )

    def batches(
        self,
        *,
        batch_size: int,
        augment: bool,
        shuffle: bool,
        generator: torch.Generator,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        n = len(self)
        device = self.images.device
        order = (
            torch.randperm(n, device=device, generator=generator)
            if shuffle
            else torch.arange(n, device=device)
        )
        for start in range(0, n, batch_size):
            yield self.take(
                index=order[start : start + batch_size],
                augment=augment,
                generator=generator,
            )

    def take(
        self, *, index: Tensor, augment: bool, generator: torch.Generator
    ) -> tuple[Tensor, Tensor]:
        x = self.images[index].float().div_(255)
        if augment:
            x = crop_flip(x=x, generator=generator)
        return x, self.labels[index]

    def sample(
        self, *, size: int, augment: bool, generator: torch.Generator
    ) -> tuple[Tensor, Tensor]:
        index = torch.randint(
            len(self), (size,), device=self.images.device, generator=generator
        )
        return self.take(index=index, augment=augment, generator=generator)


def crop_flip(
    *, x: Tensor, generator: torch.Generator, pad: int = 4
) -> Tensor:
    b, _, h, w = x.shape
    padded = torch.nn.functional.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(
        0, 2 * pad + 1, (b,), device=x.device, generator=generator
    )
    dx = torch.randint(
        0, 2 * pad + 1, (b,), device=x.device, generator=generator
    )
    rows = (torch.arange(h, device=x.device)[None, :] + dy[:, None])[
        :, None, :, None
    ]
    cols = (torch.arange(w, device=x.device)[None, :] + dx[:, None])[
        :, None, None, :
    ]
    batch = torch.arange(b, device=x.device)[:, None, None, None]
    channel = torch.arange(x.shape[1], device=x.device)[None, :, None, None]
    out = padded[batch, channel, rows, cols]
    flip = torch.rand(b, device=x.device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def _cifar(root: Path, *, name: DatasetName, train: bool) -> ImageSet:
    if name is DatasetName.CIFAR10:
        folder = root / "cifar-10-batches-py"
        files = (
            [f"data_batch_{i}" for i in range(1, 6)]
            if train
            else ["test_batch"]
        )
        key = b"labels"
    else:
        folder = root / "cifar-100-python"
        files = ["train"] if train else ["test"]
        key = b"fine_labels"
    images, labels = [], []
    for file in files:
        with (folder / file).open("rb") as handle:
            entry = pickle.load(handle, encoding="bytes")
        images.append(
            np.asarray(entry[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
        )
        labels.extend(entry[key])
    return ImageSet(
        images=torch.from_numpy(np.concatenate(images)),
        labels=torch.tensor(labels, dtype=torch.long),
    )


def _tiny(root: Path, *, train: bool) -> ImageSet:
    folder = root / "tiny-imagenet-200"
    cache = folder / ("train.npz" if train else "val.npz")
    if not cache.exists():
        wnids = sorted((folder / "wnids.txt").read_text().split())
        index = {w: i for i, w in enumerate(wnids)}
        pairs: list[tuple[Path, int]] = []
        if train:
            for wnid in wnids:
                pairs += [
                    (p, index[wnid])
                    for p in sorted(
                        (folder / "train" / wnid / "images").glob("*.JPEG")
                    )
                ]
        else:
            for line in (
                (folder / "val" / "val_annotations.txt")
                .read_text()
                .splitlines()
            ):
                file, wnid = line.split("\t")[:2]
                pairs.append((folder / "val" / "images" / file, index[wnid]))
        images = np.stack([
            np.asarray(Image.open(p).convert("RGB")).transpose(2, 0, 1)
            for p, _ in pairs
        ])
        np.savez(
            cache,
            images=images,
            labels=np.array([label for _, label in pairs]),
        )
    data = np.load(cache)
    return ImageSet(
        images=torch.from_numpy(data["images"]),
        labels=torch.from_numpy(data["labels"]).long(),
    )


def load(*, root: Path, name: DatasetName, train: bool) -> ImageSet:
    match name:
        case DatasetName.CIFAR10 | DatasetName.CIFAR100:
            return _cifar(root, name=name, train=train)
        case DatasetName.TINYIMAGENET:
            return _tiny(root, train=train)


def search_split(
    *, data: ImageSet, fraction: float, seed: int
) -> tuple[ImageSet, ImageSet]:
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(data), generator=generator)
    used = order[: int(len(data) * fraction)]
    half = len(used) // 2
    return data.subset(used[:half]), data.subset(used[half:])
