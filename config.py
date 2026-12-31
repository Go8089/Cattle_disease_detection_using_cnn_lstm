from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"

MODEL_PATH = MODEL_DIR / "cattle_cnn.pth"
CLASS_PATH = BASE_DIR / "classes.json"
DATABASE_PATH = BASE_DIR / "cattle.db"

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "webp",
    "mp4", "avi", "mov"
}

IMAGE_SIZE = 224
SEQUENCE_LENGTH = 16

MAX_CONTENT_LENGTH = 100 * 1024 * 1024

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )

