
import json
import cv2
import torch
import numpy as np

from PIL import Image
from torchvision import transforms

from config import (
    MODEL_PATH,
    CLASS_PATH,
    DEVICE,
    IMAGE_SIZE,
    SEQUENCE_LENGTH
)

from model import CattleCNN


class DiseasePredictor:

    def __init__(self):

        self.model = None
        self.classes = []

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def load_model(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained CNN-LSTM checkpoint not found."
            )

        with open(CLASS_PATH, "r") as file:
            self.classes = json.load(file)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.model = CattleCNN(
            num_classes=len(self.classes)
        )

        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint
        )

        self.model.load_state_dict(state_dict)
        self.model.to(DEVICE)
        self.model.eval()

    def preprocess_image(self, image):

        image = image.convert("RGB")
        tensor = self.transform(image)

        return tensor

    def predict_frames(self, frames):

        if self.model is None:
            self.load_model()

        processed = [
            self.preprocess_image(frame)
            for frame in frames
        ]

        with torch.inference_mode():
            probabilities = torch.cat(
                [
                    torch.softmax(
                        self.model(tensor.unsqueeze(0).to(DEVICE)),
                        dim=1,
                    )
                    for tensor in processed
                ],
                dim=0,
            )
            probabilities = probabilities.mean(dim=0)
            confidence, predicted = torch.max(
                probabilities, dim=0
            )

        index = predicted.item()

        return {
            "disease": self.classes[index],
            "confidence": round(
                confidence.item() * 100, 2
            )
        }

    def predict_image(self, image_path):

        image = Image.open(image_path)

        return self.predict_frames([image])

    def extract_video_frames(self, video_path):

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Unable to open video.")

        frames = []

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            capture.release()
            raise ValueError("Video contains no readable frames.")

        indices = np.linspace(
            0,
            total_frames - 1,
            min(SEQUENCE_LENGTH, total_frames),
            dtype=int
        )

        for index in indices:

            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            success, frame = capture.read()

            if success:
                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                frames.append(Image.fromarray(frame))

        capture.release()

        if not frames:
            raise ValueError("Could not extract video frames.")

        return frames

    def predict_video(self, video_path):

        frames = self.extract_video_frames(video_path)

        return self.predict_frames(frames)


predictor = DiseasePredictor()

