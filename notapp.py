import streamlit as st
import cv2
import time
from PIL import Image
import numpy as np
from src.detection import YOLOv8Detector
from src.captioning import BLIPCaptioner
from src.tts import TextToSpeech
from src.utils import draw_detections, setup_logging
from src.config import Config

# Page Config
st.set_page_config(page_title="ScanSphere", page_icon="👁️", layout="wide")

# Sidebar
st.sidebar.title("ScanSphere Settings")
confidence = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, Config.CONFIDENCE_THRESHOLD, 0.05)
enable_tts = st.sidebar.checkbox("Enable Text-to-Speech", value=True)
caption_interval = st.sidebar.slider("Caption Interval (s)", 2.0, 10.0, Config.CAPTION_INTERVAL, 0.5)
source_index = st.sidebar.number_input("Camera Source", value=0, step=1)

# Main Title
st.title("ScanSphere: AI-Powered Assistance")
st.markdown("Real-time object detection and scene understanding for visually impaired assistance.")

# Caching resources to avoid reloading models on every rerun
@st.cache_resource
def load_models():
    detector = YOLOv8Detector(model_path=Config.YOLO_MODEL_PATH)
    captioner = BLIPCaptioner(model_name=Config.BLIP_MODEL_NAME)
    tts = TextToSpeech()
    return detector, captioner, tts

try:
    with st.spinner("Loading AI Models..."):
        detector, captioner, tts = load_models()
    st.success("Models Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Application Logic
if "running" not in st.session_state:
    st.session_state.running = False

start_button = st.button("Start Camera")
stop_button = st.button("Stop Camera")

if start_button:
    st.session_state.running = True
if stop_button:
    st.session_state.running = False

frame_placeholder = st.empty()
caption_placeholder = st.empty()

if st.session_state.running:
    cap = cv2.VideoCapture(source_index)
    
    if not cap.isOpened():
        st.error(f"Could not open camera index {source_index}")
        st.session_state.running = False
    
    last_caption_time = 0
    
    while st.session_state.running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to read frame via OpenCV")
            break
            
        # Detection
        detections = detector.detect(frame)
        
        # Visualization
        annotated_frame = draw_detections(frame, detections)
        
        # Color Conversion for Streamlit (BGR -> RGB)
        output_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        # Display Video
        frame_placeholder.image(output_frame, channels="RGB", use_container_width=True)
        
        # Captioning & TTS
        current_time = time.time()
        if (current_time - last_caption_time) > caption_interval:
            # 1. Generate Scene Caption (BLIP)
            pil_image = Image.fromarray(output_frame)
            caption = captioner.generate_caption(pil_image)
            
            # 2. Extract Detected Objects (YOLO)
            # YOLO results object has a .boxes attribute
            detected_objects = []
            try:
                # Iterate over detections results
                for result in detections:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]
                        detected_objects.append(class_name)
            except Exception as e:
                print(f"Error parsing detections: {e}")

            # Create a summary string for TTS
            if detected_objects:
                unique_objects = list(set(detected_objects))
                object_summary = "I see " + ", ".join(unique_objects)
            else:
                object_summary = "I see no objects"

            # Combine for UI display
            ui_text = f"**Scene:** {caption} | **Objects:** {', '.join(detected_objects) if detected_objects else 'None'}"
            caption_placeholder.info(f"{ui_text}")
            
            # Speak (User requested to narrate OBJECTS present)
            if enable_tts:
                # Prioritize object enumeration as it's more accurate for "what is present"
                tts.speak(object_summary)
            
            last_caption_time = current_time
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
