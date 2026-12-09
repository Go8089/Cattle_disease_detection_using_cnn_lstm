
from pathlib import Path
from collections import defaultdict
from random import Random
import shutil

import kagglehub

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"

DATASET_NAME = "devang03mgr/cattle-diseases-datasets"

CLASS_MAP = {
    "healthy": "Healthy",
    "lumpy": "LSD",
    "foot-and-mouth": "FMD",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SEED = 42


def main():
    print("Locating Kaggle dataset...")
    source_dir = Path(kagglehub.dataset_download(DATASET_NAME))

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "Rename or remove it before preparing the dataset again."
        )

    grouped_images = defaultdict(list)

    for path in source_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        relative_parts = path.relative_to(source_dir).parts[:-1]
        matching_classes = [
            part for part in relative_parts if part.lower() in CLASS_MAP
        ]

        if not matching_classes:
            continue

        class_name = CLASS_MAP[matching_classes[-1].lower()]
        grouped_images[class_name].append(path)

    random_generator = Random(SEED)
    total_copied = 0

    for class_name in CLASS_MAP.values():
        images = grouped_images[class_name]
        random_generator.shuffle(images)

        if not images:
            raise ValueError(f"No images found for class: {class_name}")

        train_end = int(len(images) * 0.70)
        validation_end = train_end + int(len(images) * 0.15)

        splits = {
            "train": images[:train_end],
            "val": images[train_end:validation_end],
            "test": images[validation_end:],
        }

        print(f"\n{class_name}: {len(images)} images")

        for split_name, split_images in splits.items():
            destination = OUTPUT_DIR / split_name / class_name
            destination.mkdir(parents=True, exist_ok=True)

            for index, source in enumerate(split_images):
                filename = f"{index:05d}_{source.name}"
                shutil.copy2(source, destination / filename)

            print(f"  {split_name}: {len(split_images)}")
            total_copied += len(split_images)

    print(f"\nPreparation complete: {total_copied} images copied.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

