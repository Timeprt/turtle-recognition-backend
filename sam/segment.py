from PIL import Image
import numpy as np

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from .utils import get_center_point


class SAM2ModelLoader:
    def __init__(self, model_cfg, sam2_checkpoint, device):
        self.model_cfg = model_cfg
        self.sam2_checkpoint = sam2_checkpoint
        self.device = device

        self.sam2_model = build_sam2(model_cfg, sam2_checkpoint, device)
        self.predictor = SAM2ImagePredictor(self.sam2_model)

    def segment(self, image: np.ndarray):
        if isinstance(image, Image.Image):
            image = np.array(image).astype(np.uint8)
        self.predictor.set_image(image)

        input_point = get_center_point(image)
        input_label = np.array([1])

        masks, scores, _ = self.predictor.predict(
            point_coords=input_point, point_labels=input_label, multimask_output=True
        )

        masks = masks.astype(np.uint8)
        masks = [Image.fromarray(masks[i], mode="L") for i in range(masks.shape[0])]

        return masks

    def segment_batch(self, images: np.ndarray):
        if isinstance(images[0], Image.Image):
            images = [np.array(images[i]).astype(np.uint8) for i in range(len(images))]
        input_pts = [
            np.expand_dims(get_center_point(image), axis=0) for image in images
        ]
        input_label = [[[1]] for _ in range(len(images))]
        self.predictor.set_image_batch(images)
        masks_batch, scores_batch, _ = self.predictor.predict_batch(
            input_pts, input_label, box_batch=None, multimask_output=True
        )

        masks_batch = [masks.astype(np.uint8) for masks in masks_batch]
        masks_batch = [
            [
                Image.fromarray(masks_batch[j][i], mode="L")
                for i in range(len(masks_batch[j]))
            ]
            for j in range(len(masks_batch))
        ]

        return masks_batch
