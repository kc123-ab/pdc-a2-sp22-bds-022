"""PDC Assignment 2 - Food-101 classifier web app (FastAPI).

GET  /accuracy -> values from metrics.json (written by the training run, packaged in the image)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io, json, os
import torch, torch.nn as nn, torchvision
from torchvision import transforms as T
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(HERE, "model.pt"))
METRICS_PATH = os.environ.get("METRICS_PATH", os.path.join(HERE, "metrics.json"))
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(max(1, os.cpu_count() or 1))
ckpt = torch.load(MODEL_PATH, map_location="cpu")
CLASSES = ckpt["classes"]
model = torchvision.models.resnet50()
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
METRICS = json.load(open(METRICS_PATH))

# exactly the same preprocessing as the test evaluation in kaggle/train.py
IMG = ckpt.get("img_size", 224)
RESIZE = ckpt.get("resize", 256)
test_tf = T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG), T.PILToTensor()])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def load_image(data):
    im = Image.open(io.BytesIO(data))
    im.draft("RGB", (IMG, IMG))
    return im.convert("RGB")


app = FastAPI(title="Food-101 classifier SP22-BDS-022")


@app.get("/")
def root():
    return {"service": "food101", "student_id": METRICS.get("student_id"),
            "endpoints": ["/accuracy", "/predict"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS.get(k) for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        img = load_image(data)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read image")
    x = (test_tf(img).unsqueeze(0).float() - MEAN) / STD
    with torch.no_grad():
        p = torch.softmax(model(x), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
