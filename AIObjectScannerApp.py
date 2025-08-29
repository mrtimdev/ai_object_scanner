# AIObjectScannerApp.py
# This is the updated Kivy client application.
# It no longer runs the PyTorch model locally but sends images to a server.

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
from kivy.properties import ListProperty, StringProperty, BooleanProperty, NumericProperty, ObjectProperty
from kivy.metrics import dp

import cv2
import numpy as np
import requests
import io
import os
import threading
import time
import base64
from PIL import Image as PILImage

# Try to import mobile-specific modules
try:
    from plyer import camera, filechooser
    MOBILE = True
except (ImportError, NotImplementedError):
    MOBILE = False
    print("Plyer not available - running in desktop mode")

# Load KV file
Builder.load_file('scanner.kv')

class ScannerScreen(BoxLayout):
    detected_objects = ListProperty([])
    status_text = StringProperty("Ready to scan")
    is_processing = BooleanProperty(False)
    confidence_threshold = NumericProperty(0.5)
    current_image = ObjectProperty(None)
    
    # Replace the ObjectDetector class with a simple server URL
    SERVER_URL = "http://127.0.0.1:8000" # Change this to your server's IP address and port if needed

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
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
            root.withdraw()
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
        """Send the current image to the server for detection"""
        if self.current_image is None:
            self.status_text = "Please load an image first"
            return
        
        self.is_processing = True
        self.status_text = "Sending image to server..."
        
        # Run the network request in a background thread
        thread = threading.Thread(target=self._send_image_to_server)
        thread.daemon = True
        thread.start()
    
    def _send_image_to_server(self):
        """Send image to FastAPI server and process response (runs in background thread)"""
        try:
            # Create a byte stream from the image
            img_byte_arr = io.BytesIO()
            self.current_image.save(img_byte_arr, format='JPEG')
            img_byte_arr.seek(0)
            
            files = {'file': ('image.jpg', img_byte_arr, 'image/jpeg')}
            payload = {'confidence': self.confidence_threshold}
            
            response = requests.post(f"{self.SERVER_URL}/detect", files=files, data=payload)
            response.raise_for_status()  # Raises an exception for bad status codes
            
            data = response.json()
            object_counts = data.get('object_counts', {})
            encoded_image = data.get('processed_image')
            
            # Update UI in main thread
            Clock.schedule_once(lambda dt: self._update_ui_after_detection(object_counts, encoded_image))
            
        except requests.exceptions.ConnectionError as e:
            Clock.schedule_once(lambda dt: self._handle_detection_error(f"Server connection error: {e}"))
        except requests.exceptions.RequestException as e:
            Clock.schedule_once(lambda dt: self._handle_detection_error(f"Request error: {e}"))
        except Exception as e:
            Clock.schedule_once(lambda dt: self._handle_detection_error(f"Unexpected error: {e}"))
    
    def _update_ui_after_detection(self, object_counts, encoded_image):
        """Update UI after detection completes"""
        try:
            if encoded_image:
                # Decode the base64 string and create a PIL Image
                image_bytes = base64.b64decode(encoded_image)
                processed_pil_image = PILImage.open(io.BytesIO(image_bytes))
                self.display_image(processed_pil_image)
            
            # Update detected objects list from the counts dictionary
            detected_objects_list = [f"{obj}: {count}" for obj, count in object_counts.items()]
            
            self.detected_objects = detected_objects_list
            total_objects = sum(object_counts.values())
            self.status_text = f"Detected {total_objects} objects"
            
        except Exception as e:
            self.status_text = f"Error updating UI: {str(e)}"
        
        finally:
            self.is_processing = False
    
    def _handle_detection_error(self, error_message):
        """Handle detection errors"""
        self.status_text = error_message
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
                pass # Not on Android or permissions already granted


if __name__ == '__main__':
    AIObjectScannerApp().run()
