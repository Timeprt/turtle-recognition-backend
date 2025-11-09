import os
from typing import List

import PIL
import numpy as np

from ultralytics import YOLO


class ModelLoader:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise ValueError(f"Model file {model_path} does not exist.")
        self.model = YOLO(model_path)


    def predict(self, image_paths: List[PIL.Image.Image | np.ndarray]) -> List[List[str]]:
        results = self.model(image_paths)
        preds = [[res.names[idx] for idx in res.probs.top5] for res in results]
        return preds


if __name__ == "__main__":
    model = ModelLoader("runs/classify/yolo11m-multicls/weights/best.pt")
    results = model.predict(
        [
            "../../datasets/turtle_seg_aug/test/Chinesepondturtle/00000001_Chinesepondturtle.jpg",
            "../../datasets/turtle_seg_aug/test/Chinesepondturtle/00000004_Chinesepondturtle.jpg",
        ]
    )
