from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.progressbar import ProgressBar
from kivy.uix.filechooser import FileChooserIconView
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.core.window import Window
from kivy.lang import Builder
from kivy.properties import ListProperty, StringProperty, BooleanProperty, NumericProperty
from kivy.metrics import dp

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image as PILImage
import requests
import io
import os
import threading
import time
from kivy.properties import ObjectProperty

# Try to import mobile-specific modules
try:
    from plyer import camera, filechooser
    MOBILE = True
except (ImportError, NotImplementedError):
    MOBILE = False
    print("Plyer not available - running in desktop mode")

# Load KV file
Builder.load_file('scanner.kv')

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
            boxes = pred_boxes[keep]
            scores = pred_scores[keep]
            labels = pred_labels[keep]
            
            return boxes, scores, labels
        except Exception as e:
            print(f"Error during detection: {e}")
            return [], [], []
    
    def draw_boxes(self, image, boxes, scores, labels):
        """Draw bounding boxes and labels on image"""
        try:
            img = np.array(image).copy()
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            for i, box in enumerate(boxes):
                # Generate a unique color for each object type
                color = (
                    int(hash(COCO_INSTANCE_CATEGORY_NAMES[labels[i]]) % 200 + 55),
                    int(hash(COCO_INSTANCE_CATEGORY_NAMES[labels[i]][::-1]) % 200 + 55),
                    int(hash(COCO_INSTANCE_CATEGORY_NAMES[labels[i]] + "salt") % 200 + 55)
                )
                
                x1, y1, x2, y2 = map(int, box)
                
                # Draw rectangle
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                
                # Create label text
                label = f"{COCO_INSTANCE_CATEGORY_NAMES[labels[i]]}: {scores[i]:.2f}"
                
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


class ScannerScreen(BoxLayout):
    detected_objects = ListProperty([])
    status_text = StringProperty("Ready to scan")
    is_processing = BooleanProperty(False)
    confidence_threshold = NumericProperty(0.5)
    current_image = ObjectProperty(None) 
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.detector = ObjectDetector()
        self.current_image = None
    
    def capture_image(self):
        """Capture image from camera"""
        if MOBILE:
            try:
                camera.take_picture(
                    on_complete=self.on_camera_capture,
                    filename=f"/storage/emulated/0/DCIM/object_scanner_{int(time.time())}.jpg"
                )
                self.status_text = "Capturing image..."
            except Exception as e:
                self.status_text = f"Camera error: {str(e)}"
        else:
            # Desktop fallback - open file chooser
            self.select_image()
    
    def on_camera_capture(self, filename):
        """Handle camera capture completion"""
        if filename:
            self.load_image(filename)
    
    def select_image(self):
        """Select image from gallery"""
        if MOBILE:
            try:
                filechooser.open_file(
                    on_selection=self.on_file_selected,
                    filters=["*.png", "*.jpg", "*.jpeg"]
                )
            except Exception as e:
                self.status_text = f"File chooser error: {str(e)}"
        else:
            # Desktop fallback
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()  # Hide the main window
            file_path = filedialog.askopenfilename(
                filetypes=[("Image files", "*.png;*.jpg;*.jpeg")]
            )
            root.destroy()
            
            if file_path:
                self.on_file_selected([file_path])
    
    def on_file_selected(self, selection):
        """Handle file selection"""
        if selection:
            self.load_image(selection[0])
    
    def load_image(self, path):
        """Load image from path"""
        try:
            self.current_image = PILImage.open(path).convert("RGB")
            # Resize if too large for mobile
            max_size = (800, 800)
            if self.current_image.size[0] > max_size[0] or self.current_image.size[1] > max_size[1]:
                self.current_image.thumbnail(max_size, PILImage.Resampling.LANCZOS)
            
            self.display_image(self.current_image)
            self.status_text = "Image loaded. Press Detect to analyze."
            self.detected_objects = []  # Clear previous results
        except Exception as e:
            self.status_text = f"Error loading image: {str(e)}"
    
    def display_image(self, image):
        """Display image in the image widget"""
        try:
            # Convert PIL Image to texture
            img_array = np.array(image)
            buf = cv2.flip(img_array, 0).tobytes()
            
            texture = Texture.create(size=(image.width, image.height), colorfmt='rgb')
            texture.blit_buffer(buf, colorfmt='rgb', bufferfmt='ubyte')
            
            self.ids.image_display.texture = texture
            self.ids.image_display.size = (image.width, image.height)
        except Exception as e:
            self.status_text = f"Error displaying image: {str(e)}"
    
    def detect_objects(self):
        """Detect objects in the current image"""
        if self.current_image is None:
            self.status_text = "Please load an image first"
            return
        
        self.is_processing = True
        self.status_text = "Detecting objects..."
        
        # Run detection in a background thread
        thread = threading.Thread(target=self._perform_detection)
        thread.daemon = True
        thread.start()
    
    def _perform_detection(self):
        """Perform object detection (runs in background thread)"""
        try:
            boxes, scores, labels = self.detector.detect_objects(
                self.current_image, self.confidence_threshold
            )
            
            # Update UI in main thread
            Clock.schedule_once(lambda dt: self._update_ui_after_detection(boxes, scores, labels))
            
        except Exception as e:
            Clock.schedule_once(lambda dt: self._handle_detection_error(e))
    
    def _update_ui_after_detection(self, boxes, scores, labels):
        """Update UI after detection completes"""
        try:
            # Draw boxes on image
            processed_image = self.detector.draw_boxes(self.current_image, boxes, scores, labels)
            processed_pil = PILImage.fromarray(processed_image)
            
            # Display processed image
            self.display_image(processed_pil)
            
            # Update detected objects list
            objects_count = {}
            
            for i, label in enumerate(labels):
                object_name = COCO_INSTANCE_CATEGORY_NAMES[label]
                if object_name in objects_count:
                    objects_count[object_name] += 1
                else:
                    objects_count[object_name] = 1
            
            detected_objects_list = []
            for obj, count in objects_count.items():
                detected_objects_list.append(f"{obj}: {count}")
            
            self.detected_objects = detected_objects_list
            self.status_text = f"Detected {len(boxes)} objects"
            
        except Exception as e:
            self.status_text = f"Error updating UI: {str(e)}"
        
        finally:
            self.is_processing = False
    
    def _handle_detection_error(self, error):
        """Handle detection errors"""
        self.status_text = f"Error during detection: {str(error)}"
        self.is_processing = False
    
    def clear_results(self):
        """Clear current results"""
        self.current_image = None
        self.detected_objects = []
        self.ids.image_display.texture = None
        self.status_text = "Ready to scan"


class AIObjectScannerApp(App):
    def build(self):
        self.title = "AI Object Scanner"
        # Set window size for desktop
        if not MOBILE:
            Window.size = (800, 900)
        return ScannerScreen()
    
    def on_start(self):
        # Request camera permissions on Android
        if MOBILE:
            try:
                from android.permissions import request_permissions, Permission # pyright: ignore[reportMissingImports]
                request_permissions([Permission.CAMERA, Permission.READ_EXTERNAL_STORAGE, 
                                   Permission.WRITE_EXTERNAL_STORAGE])
            except:
                pass  # Not on Android or permissions already granted


if __name__ == '__main__':
    AIObjectScannerApp().run()