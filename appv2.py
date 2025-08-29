# app.py
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import time
import io
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av

# Set page configuration
st.set_page_config(
    page_title="AI Object Scanner",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load pre-trained model with updated syntax
@st.cache_resource
def load_model():
    # Use the updated syntax to avoid deprecation warnings
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    model.eval()
    return model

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

def detect_objects(image, model, confidence_threshold=0.5):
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
    
    return boxes, scores, labels

def draw_boxes(image, boxes, scores, labels):
    """Draw bounding boxes and labels on image"""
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

def pil_to_bytes(img):
    """Convert PIL image to bytes for download"""
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

class VideoProcessor:
    def __init__(self, confidence_threshold):
        self.confidence_threshold = confidence_threshold
        self.model = load_model()
    
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        # Detect objects
        boxes, scores, labels = detect_objects(
            pil_img, self.model, self.confidence_threshold
        )
        
        # Draw bounding boxes
        processed_img = draw_boxes(pil_img, boxes, scores, labels)
        processed_img_bgr = cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR)
        
        return av.VideoFrame.from_ndarray(processed_img_bgr, format="bgr24")

def main():
    st.title("🔍 AI Object Scanner")
    st.markdown("Upload an image or use your camera to detect objects in real-time!")
    
    # Initialize session state
    if 'processed_image' not in st.session_state:
        st.session_state.processed_image = None
    if 'detection_time' not in st.session_state:
        st.session_state.detection_time = None
    if 'objects_detected' not in st.session_state:
        st.session_state.objects_detected = None
    
    # Sidebar
    st.sidebar.header("Settings")
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.5, 
        step=0.05,
        help="Adjust the minimum confidence level for object detection"
    )
    
    # Input method selection
    input_method = st.sidebar.radio(
        "Input Method",
        ["Image Upload", "Camera Capture", "Real-time Camera"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This AI Object Scanner uses a pre-trained Faster R-CNN model with a ResNet-50 backbone. "
        "It can detect 80 different types of objects from the COCO dataset."
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input")
        
        if input_method == "Image Upload":
            # File upload
            uploaded_file = st.file_uploader(
                "Choose an image...", 
                type=["jpg", "jpeg", "png"],
                help="Select an image file to analyze"
            )
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Original Image", use_column_width=True)
            else:
                st.info("Please upload an image to get started.")
                # Display sample image
                sample_image = np.ones((300, 400, 3), dtype=np.uint8) * 200
                sample_image = cv2.putText(sample_image, "Upload Image Here", (50, 150), 
                                         cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
                st.image(sample_image, caption="Sample Placeholder", use_column_width=True)
                
        elif input_method == "Camera Capture":
            # Camera capture
            camera_image = st.camera_input("Take a picture")
            
            if camera_image is not None:
                image = Image.open(camera_image).convert("RGB")
                st.image(image, caption="Captured Image", use_column_width=True)
            else:
                st.info("Please allow camera access and take a picture.")
                
        elif input_method == "Real-time Camera":
            st.info("Real-time object detection using your camera. Click start below.")
            # Real-time camera processing will be handled separately
    
    with col2:
        st.subheader("Output")
        
        if input_method in ["Image Upload", "Camera Capture"]:
            if (input_method == "Image Upload" and uploaded_file is not None) or \
               (input_method == "Camera Capture" and camera_image is not None):
                
                if st.button("Detect Objects", type="primary"):
                    with st.spinner("Analyzing image..."):
                        start_time = time.time()
                        model = load_model()
                        boxes, scores, labels = detect_objects(
                            image, model, confidence_threshold
                        )
                        end_time = time.time()
                        
                        # Draw bounding boxes
                        processed_image = draw_boxes(image, boxes, scores, labels)
                        
                        # Update session state
                        st.session_state.processed_image = processed_image
                        st.session_state.detection_time = end_time - start_time
                        st.session_state.objects_detected = len(boxes)
                
                if st.session_state.processed_image is not None:
                    st.image(
                        st.session_state.processed_image, 
                        caption="Detected Objects", 
                        use_column_width=True
                    )
                    
                    # Display detection info
                    st.success(f"Detected {st.session_state.objects_detected} objects in "
                              f"{st.session_state.detection_time:.2f} seconds")
                    
                    # Show detected objects list
                    st.subheader("Detected Objects")
                    boxes, scores, labels = detect_objects(image, load_model(), confidence_threshold)
                    
                    objects = {}
                    for i, label in enumerate(labels):
                        object_name = COCO_INSTANCE_CATEGORY_NAMES[label]
                        if object_name in objects:
                            objects[object_name] += 1
                        else:
                            objects[object_name] = 1
                    
                    for obj, count in objects.items():
                        st.write(f"- {obj}: {count}")
                    
                    # Download button for processed image
                    processed_pil = Image.fromarray(st.session_state.processed_image)
                    img_bytes = pil_to_bytes(processed_pil)
                    st.download_button(
                        label="Download Processed Image",
                        data=img_bytes,
                        file_name="detected_objects.jpg",
                        mime="image/jpeg",
                        key="download_button"
                    )
            else:
                st.info("Processed image will appear here after analysis.")
                # Display sample detection image
                sample_detection = np.ones((300, 400, 3), dtype=np.uint8) * 200
                # Draw some sample rectangles
                sample_detection = cv2.rectangle(sample_detection, (50, 50), (150, 150), (0, 200, 0), 3)
                sample_detection = cv2.putText(sample_detection, "person: 0.95", (55, 40), 
                                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
                
                sample_detection = cv2.rectangle(sample_detection, (200, 80), (300, 180), (200, 0, 0), 3)
                sample_detection = cv2.putText(sample_detection, "car: 0.87", (205, 70), 
                                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 0, 0), 2)
                st.image(sample_detection, caption="Sample Detection", use_column_width=True)
                
        elif input_method == "Real-time Camera":
            st.info("Real-time object detection is active. Objects will be highlighted as they're detected.")
            
            # Real-time camera processing
            try:
                # For real-time processing, we need to use webrtc
                RTC_CONFIGURATION = RTCConfiguration(
                    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
                )
                
                ctx = webrtc_streamer(
                    key="object-detection",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_CONFIGURATION,
                    media_stream_constraints={"video": True, "audio": False},
                    video_processor_factory=lambda: VideoProcessor(confidence_threshold),
                    async_processing=True,
                )
            except Exception as e:
                st.error(f"Camera error: {str(e)}")
                st.info("Please make sure you're using a supported browser and have allowed camera access.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>Built with Streamlit, PyTorch, and OpenCV</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()