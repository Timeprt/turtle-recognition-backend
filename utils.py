import PIL
import PIL.Image
import cv2
import numpy as np


def remove_outliers(mask, kernel_size: int = 500):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)

    areas = stats[1:, cv2.CC_STAT_AREA]

    cleaned_mask = np.zeros_like(mask)
    label = np.argmax(areas) + 1
    # for label in range(1, num_labels):
    #     if areas[label] >= min_area_threshold:
    cleaned_mask[labels == label] = 1

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel)

    return (cleaned_mask > 0).astype(np.uint8)


def get_mask_bbox(mask: np.ndarray, scale=1.2):
    coords = np.column_stack(np.where(mask > 0))
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    w_half = (max(x_max - x_min, y_max - y_min)) * scale / 2
    h_half = (max(x_max - x_min, y_max - y_min)) * scale / 2

    x_min = int(cx - w_half)
    x_max = int(cx + w_half)
    y_min = int(cy - h_half)
    y_max = int(cy + h_half)

    return x_min, y_min, x_max, y_max


def crop_with_mask(image: np.ndarray, mask: np.ndarray, scale=1.2):
    if isinstance(image, PIL.Image.Image) and isinstance(mask, PIL.Image.Image):
        image = np.array(image).astype(np.uint8)
        mask = np.array(mask).astype(np.uint8)
    x_min, y_min, x_max, y_max = get_mask_bbox(mask, scale=scale)

    h, w = image.shape[:2]
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w, x_max)
    y_max = min(h, y_max)

    image = image[y_min:y_max, x_min:x_max]
    mask_cropped = mask[y_min:y_max, x_min:x_max]
    image[~mask_cropped.astype(bool)] = 0

    return image