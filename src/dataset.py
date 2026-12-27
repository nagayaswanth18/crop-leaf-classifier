import torch
from torchvision.transforms import v2
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms() -> tuple[v2.Compose, v2.Compose]:
    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(IMAGE_SIZE),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    val_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(IMAGE_SIZE),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, val_transform

DATA_DIR = Path("data")


def get_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = 32,
) -> tuple[DataLoader, DataLoader, list[str]]:
    train_transform, val_transform = get_transforms()

    train_dataset = ImageFolder(root=data_dir / "train", transform=train_transform)
    val_dataset = ImageFolder(root=data_dir / "val", transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, train_dataset.classes


if __name__ == "__main__":
    train_loader, val_loader, class_names = get_dataloaders()
    images, labels = next(iter(train_loader))
    print("Classes:", class_names)
    print("Train batches:", len(train_loader), "| Val batches:", len(val_loader))
    print("Batch image shape:", images.shape, "| Dtype:", images.dtype)
    print("Batch labels shape:", labels.shape, "| Sample labels:", labels[:10].tolist())