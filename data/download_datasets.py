
import kagglehub
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "data" / "raw"
DATASET_DIR.mkdir(parents=True, exist_ok=True)


def download_kaggle_dataset(dataset_name, folder_name):

    print(f"\nDownloading: {dataset_name}")

    try:
        # Download dataset through KaggleHub
        downloaded_path = kagglehub.dataset_download(
            dataset_name
        )

        downloaded_path = Path(downloaded_path)

        print("Download successful!")
        print("Original path:", downloaded_path)

        # Keep dataset in its original structure.
        # KaggleHub also maintains its own cache.
        destination = DATASET_DIR / folder_name

        print("Dataset location:", downloaded_path)
        print("Project dataset folder:", destination)

        return downloaded_path

    except Exception as error:

        print(f"Download failed: {error}")
        return None


if __name__ == "__main__":

    datasets = {
        "cattle_diseases": (
            "devang03mgr/cattle-diseases-datasets"
        )
    }

    for folder, dataset in datasets.items():

        path = download_kaggle_dataset(
            dataset,
            folder
        )

        if path:
            print("\nDataset files:")

            for file in list(path.rglob("*"))[:20]:
                if file.is_file():
                    print(file.relative_to(path))

