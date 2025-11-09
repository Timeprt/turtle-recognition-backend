from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from io import BytesIO
import base64
import numpy as np
import os

from yolo import ModelLoader
from sam import SAM2ModelLoader
from utils import crop_with_mask

app = FastAPI()

DEVICE = "cpu"
YOLO_MODEL_PATH = r"./yolo/best.pt"
SAM2_MODEL_CFG = r"H:\FiveBig\Turtle Recognition\turtle_classify_Project\turtle_classify\api\sam\sam2.1_hiera_b+.yaml"
SAM2_CHECKPOINT = r"H:\FiveBig\Turtle Recognition\turtle_classify_Project\turtle_classify\api\sam\sam2.1_hiera_base_plus.pt"

try:
    yolo_model_loader = ModelLoader(YOLO_MODEL_PATH)
    sam_model_loader = SAM2ModelLoader(SAM2_MODEL_CFG, SAM2_CHECKPOINT, DEVICE)
except Exception as e:
    raise RuntimeError(f"模型加载失败: {e}")


def image_to_base64(img) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    elif not isinstance(img, Image.Image):
        raise ValueError("Unsupported image type for base64 conversion.")
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


@app.post("/recognize_best_with_all_crops/")
async def recognize_best_with_all_crops(file: UploadFile = File(...)):
    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无法读取图片: {e}")

    original_b64 = image_to_base64(image)

    # SAM2 分割
    masks = sam_model_loader.segment(image)
    if not masks:
        raise HTTPException(status_code=400, detail="未检测到任何mask")

    cropped_images = []
    cropped_b64_list = []

    for mask in masks:
        mask = mask.resize(image.size)
        cropped = crop_with_mask(image, mask)
        cropped_images.append(cropped)
        cropped_b64_list.append(image_to_base64(cropped))

    predictions = yolo_model_loader.predict(cropped_images)

    top_labels = [pred[0] for pred in predictions]
    label_counts = {}
    for label in top_labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    top_prediction = max(label_counts, key=label_counts.get)

    return JSONResponse({
        "original": original_b64,
        "cropped_images": cropped_b64_list,
        "prediction": top_prediction
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
