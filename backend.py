from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
from pathlib import Path
import numpy as np
from io import BytesIO
from PIL import Image

app = FastAPI()

# CORS (open for dev; restrict later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

HERE = Path(__file__).resolve().parent
MODEL_CANDIDATES = ["FR4model.h5", "FR4model.keras", "model.h5", "model.keras"]

model_path = None
for name in MODEL_CANDIDATES:
    p = HERE / name
    if p.exists():
        model_path = p
        break

if not model_path:
    raise FileNotFoundError(
        f"No model file found in {HERE}. Tried: {', '.join(MODEL_CANDIDATES)}"
    )

print(f"[BOOT] Loading model: {model_path} (size={model_path.stat().st_size} bytes)")
try:
    model = load_model(str(model_path))
    print("[BOOT] Model loaded OK")
except OSError as e:
    # Most common: corrupted H5 (“file signature not found”) or locked file
    raise OSError(f"Failed to load model at {model_path}: {e}")

fruits_class = {
    0: 'fresh_apples',
    1: 'fresh_banana',
    2: 'fresh_oranges',
    3: 'rotten_apples',
    4: 'rotten_banana',
    5: 'rotten_oranges'
}

def preprocess_image(pil_img: Image.Image):
    img = pil_img.resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

@app.get("/health")
def health():
    return {"ok": True, "model": model_path.name}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(BytesIO(contents)).convert("RGB")
    x = preprocess_image(image)
    preds = model.predict(x)
    class_id = int(np.argmax(preds))
    confidence = float(preds[0][class_id])
    return {"class": fruits_class[class_id], "confidence": round(confidence, 4)}
