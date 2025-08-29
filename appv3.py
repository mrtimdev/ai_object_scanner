from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image
import io
import numpy as np
import json

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()

# COCO class labels
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
    'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut',
    'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A',
    'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

def detect_objects(image, confidence_threshold=0.5):
    """Detect objects in image using the pre-trained model"""
    # Transform image for model input
    transform = T.Compose([T.ToTensor()])
    img_tensor = transform(image)
    
    with torch.no_grad():
        predictions = model([img_tensor])
    
    # Process predictions
    pred_boxes = predictions[0]['boxes'].cpu().numpy()
    pred_scores = predictions[0]['scores'].cpu().numpy()
    pred_labels = predictions[0]['labels'].cpu().numpy()
    
    # Filter predictions based on confidence threshold
    keep = pred_scores >= confidence_threshold
    boxes = pred_boxes[keep]
    scores = pred_scores[keep]
    labels = pred_labels[keep]
    
    # Format results
    results = []
    for i, box in enumerate(boxes):
        results.append({
            "label": COCO_INSTANCE_CATEGORY_NAMES[labels[i]],
            "confidence": float(scores[i]),
            "x": float(box[0]),
            "y": float(box[1]),
            "width": float(box[2] - box[0]),
            "height": float(box[3] - box[1])
        })
    
    return results

@app.post("/detect")
async def detect_objects_endpoint(file: UploadFile = File(...)):
    # Read image file
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Detect objects
    results = detect_objects(image)
    
    return {"results": results}

@app.get("/")
async def root():
    return {"message": "AI Object Detection API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)