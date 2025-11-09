import numpy as np


def get_center_point(image: np.ndarray):
    h, w = image.shape[:2]
    return np.array([[w // 2, h // 2]])