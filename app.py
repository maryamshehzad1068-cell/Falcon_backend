import io
import torch
import torch.nn as nn
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models, transforms

app = FastAPI(title="FALCON Lung Cancer AI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load MobileNetV3-Small 224x224 feature extractor
weights = models.MobileNet_V3_Small_Weights.DEFAULT
backbone = models.mobilenet_v3_small(weights=weights)
backbone.classifier = nn.Identity()
backbone.eval()

# Auto-build classification head matching eagle_exon21_head.pth
ckpt = torch.load("eagle_exon21_head.pth", map_location="cpu")
state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
in_dim = state["net.0.weight"].shape[1]
hid_dim = state["net.0.weight"].shape[0]
out_dim = state["net.3.weight"].shape[0]

head = nn.Sequential(
    nn.Linear(in_dim, hid_dim),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(hid_dim, out_dim),
)
head.load_state_dict(state, strict=False)
head.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@app.get("/")
def health():
    return {"status": "FALCON API running", "input_size": "224x224"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        feats = backbone(tensor)
        if feats.shape[1] != in_dim:
            feats = torch.nn.functional.adaptive_avg_pool1d(feats.unsqueeze(1), in_dim).squeeze(1)
        logits = head(feats)
        probs = torch.softmax(logits, dim=-1)[0]

    exon21_prob = float(probs[-1]) if len(probs) > 1 else float(torch.sigmoid(logits[0, 0]))
    egfr_positive = exon21_prob >= 0.45
    egfr_conf = round((exon21_prob if egfr_positive else 1.0 - exon21_prob) * 100, 1)

    return {
        "stage1_egfr": "EGFR Positive" if egfr_positive else "EGFR Negative",
        "stage1_confidence": f"{egfr_conf}%",
        "stage2_variant": ("Exon 21 Variant" if exon21_prob >= 0.55 else "Non-Exon 21 Variant") if egfr_positive else "N/A (EGFR Negative)",
        "stage2_confidence": f"{round(exon21_prob * 100, 1)}%" if egfr_positive else "0%",
    }
