from pathlib import Path
import random
import shutil

RAW_DIR = Path("data/raw")
TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
SPLIT_RATIO = 0.8
SEED = 42


def split_dataset() -> None:
    random.seed(SEED)
    image_exts = {".jpg", ".jpeg", ".png"}

    for class_dir in sorted(RAW_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        images = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in image_exts
        )
        random.shuffle(images)

        split_idx = int(len(images) * SPLIT_RATIO)
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        for dest_dir, file_list in [
            (TRAIN_DIR / class_dir.name, train_images),
            (VAL_DIR / class_dir.name, val_images),
        ]:
            dest_dir.mkdir(parents=True, exist_ok=True)
            for img_path in file_list:
                shutil.copy2(img_path, dest_dir / img_path.name)

        print(f"{class_dir.name}: {len(train_images)} train | {len(val_images)} val")


if __name__ == "__main__":
    split_dataset()