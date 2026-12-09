
from pathlib import Path
from collections import Counter
from PIL import Image

import kagglehub

DATASET_NAME = "devang03mgr/cattle-diseases-datasets"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def inspect_dataset():
    print("Downloading / locating dataset...")

    dataset_path = Path(
        kagglehub.dataset_download(DATASET_NAME)
    )

    print(f"\nDataset location: {dataset_path}")

    image_files = [
        path for path in dataset_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"\nTotal images: {len(image_files)}")

    print("\nFolder distribution:")

    folder_counts = Counter(
        path.parent.name for path in image_files
    )

    for folder, count in sorted(folder_counts.items()):
        print(f"{folder}: {count} images")

    print("\nChecking image files...")

    valid_images = 0
    corrupted_images = []

    for path in image_files:
        try:
            with Image.open(path) as image:
                image.verify()
            valid_images += 1

        except Exception:
            corrupted_images.append(path)

    print(f"Valid images: {valid_images}")
    print(f"Corrupted images: {len(corrupted_images)}")

    if corrupted_images:
        print("\nCorrupted file examples:")
        for path in corrupted_images[:10]:
            print(path)

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    inspect_dataset()

