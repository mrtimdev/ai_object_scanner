# server.py
# This is the FastAPI backend that handles object detection.
# It runs a heavy PyTorch model and provides a REST API for the Kivy app.

from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from PIL import Image as PILImage
import io
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import numpy as np
import cv2
import base64

# COCO class labels - moved here from the client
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

# This class should be identical to the one in your original Kivy app,
# as the detection logic remains the same.
class ObjectDetector:
    def __init__(self):
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the pre-trained model"""
        try:
            self.model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
            self.model.eval()
            print("Model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

    def detect_objects(self, image, confidence_threshold=0.5):
        """Detect objects in image using the pre-trained model"""
        if self.model is None:
            self.load_model()
            if self.model is None:
                return [], [], []
        
        try:
            # Transform image for model input
            transform = T.Compose([T.ToTensor()])
            img_tensor = transform(image)
            
            with torch.no_grad():
                predictions = self.model([img_tensor])
            
            # Process predictions
            pred_boxes = predictions[0]['boxes'].cpu().numpy()
            pred_scores = predictions[0]['scores'].cpu().numpy()
            pred_labels = predictions[0]['labels'].cpu().numpy()
            
            # Filter predictions based on confidence threshold
            keep = pred_scores >= confidence_threshold
            boxes = pred_boxes[keep].tolist()
            scores = pred_scores[keep].tolist()
            labels = pred_labels[keep].tolist()
            
            # Map labels to human-readable names
            object_names = [COCO_INSTANCE_CATEGORY_NAMES[label] for label in labels]
            
            return boxes, scores, object_names
        except Exception as e:
            print(f"Error during detection: {e}")
            return [], [], []
    
    def draw_boxes(self, image, boxes, scores, object_names):
        """Draw bounding boxes and labels on image"""
        try:
            img = np.array(image).copy()
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            for i, box in enumerate(boxes):
                # Generate a unique color for each object type
                color = (
                    int(hash(object_names[i]) % 200 + 55),
                    int(hash(object_names[i][::-1]) % 200 + 55),
                    int(hash(object_names[i] + "salt") % 200 + 55)
                )
                
                x1, y1, x2, y2 = map(int, box)
                
                # Draw rectangle
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                
                # Create label text
                label = f"{object_names[i]}: {scores[i]:.2f}"
                
                # Draw label background
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                cv2.rectangle(img, (x1, y1-text_height-10), (x1+text_width, y1), color, -1)
                
                # Put label text
                cv2.putText(img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error drawing boxes: {e}")
            return np.array(image)

# Initialize the FastAPI app and the object detector
app = FastAPI()
detector = ObjectDetector()

# Define the response model for our API endpoint
class DetectionResult(BaseModel):
    object_counts: Dict[str, int]
    processed_image: str

# Define the detection endpoint
@app.post("/detect", response_model=DetectionResult)
async def detect_image(file: UploadFile = File(...), confidence: float = 0.5):
    """
    Accepts an image file, detects objects, and returns a JSON object
    with the object counts and the processed image as a base64 string.
    """
    # Check if the model is loaded
    if detector.model is None:
        raise HTTPException(status_code=503, detail="Model is still loading or failed to load.")

    try:
        # Read the image from the uploaded file
        image_data = await file.read()
        original_image = PILImage.open(io.BytesIO(image_data)).convert("RGB")
        
        # Perform object detection to get boxes, scores, and names
        boxes, scores, object_names = detector.detect_objects(original_image, confidence_threshold=confidence)
        
        # Draw the bounding boxes on the original image
        processed_img_np = detector.draw_boxes(original_image, boxes, scores, object_names)
        
        # Convert the processed NumPy array to a PIL Image, then to a base64 string
        processed_pil_image = PILImage.fromarray(processed_img_np)
        buffered = io.BytesIO()
        processed_pil_image.save(buffered, format="JPEG")
        encoded_image = base64.b64encode(buffered.getvalue()).decode('utf-8')

        # Count the detected objects
        object_counts = {}
        for name in object_names:
            if name in object_counts:
                object_counts[name] += 1
            else:
                object_counts[name] = 1
        
        return {"object_counts": object_counts, "processed_image": encoded_image}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred during detection: {str(e)}")
