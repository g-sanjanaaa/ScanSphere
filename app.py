import streamlit as st
import streamlit.components.v1 as components
import cv2
import time
import numpy as np
from PIL import Image
import threading
import queue
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, RTCConfiguration, WebRtcMode

from src.detection import YOLOv8Detector
from src.captioning import BLIPCaptioner
from src.utils import draw_detections, setup_logging
from src.config import Config

# Page Config
st.set_page_config(page_title="ScanSphere", page_icon="👁️", layout="wide")

# Sidebar
st.sidebar.title("ScanSphere Settings")
confidence = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, Config.CONFIDENCE_THRESHOLD, 0.05)
enable_tts = st.sidebar.checkbox("Enable Text-to-Speech", value=True)
caption_interval = st.sidebar.slider("Caption Interval (s)", 2.0, 10.0, Config.CAPTION_INTERVAL, 0.5)

# Main Title
st.title("ScanSphere: Mobile AI Assistance")
st.markdown("Real-time object detection processing video from **your device's camera**.")

# Caching resources
@st.cache_resource
def load_models():
    detector = YOLOv8Detector(model_path=Config.YOLO_MODEL_PATH)
    captioner = BLIPCaptioner(model_name=Config.BLIP_MODEL_NAME)
    return detector, captioner

try:
    with st.spinner("Loading AI Models..."):
        detector, captioner = load_models()
    st.success("Models Loaded! Ready to start.")
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Queue for passing text to the UI for TTS
# Since webrtc process is in a separate thread/context, we need a way to send messages back.
# However, Streamlit reruns the script on interaction. 
# We'll use a session state queue or just a global mechanism isn't easy with webrtc callbacks.
# Simple approach: The transformer updates a shared state/queue, and a loop in the main thread reads it.

if "tts_queue" not in st.session_state:
    st.session_state.tts_queue = queue.Queue()

# Lock for thread safety
lock = threading.Lock()

class ScanSphereProcessor(VideoTransformerBase):
    def __init__(self):
        self.last_caption_time = 0
        self.tts_queue = queue.Queue()
        
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Detection
        # YOLOv8
        try:
            detections = detector.detect(img)
            annotated_frame = draw_detections(img, detections)
        except Exception as e:
            print(f"Detection Error: {e}")
            annotated_frame = img

        # Logic for Captioning/TTS
        current_time = time.time()
        if (current_time - self.last_caption_time) > caption_interval:
            try:
                # 1. Generate Scene Caption (BLIP)
                # Convert BGR (OpenCV) to RGB (PIL) for BLIP
                pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                scene_caption = captioner.generate_caption(pil_image)

                # 2. Objects
                detected_objects = []
                for result in detections:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        class_name = result.names[class_id]
                        detected_objects.append(class_name)
                
                # 3. Summary Construction
                object_text = ""
                if detected_objects:
                    unique_objects = list(set(detected_objects))
                    object_text = "I see " + ", ".join(unique_objects)
                
                # Prepare final output text
                # Combine scene caption and object list
                # full_text = f"{scene_caption}. {object_text}"
                full_text = f"{scene_caption}."
                
                # Visual feedback on the video frame
                # Draw black background rectangle for text readability
                cv2.rectangle(annotated_frame, (5, 5), (600, 60), (0, 0, 0), -1)
                cv2.putText(annotated_frame, f"Caption: {scene_caption}", (10, 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if object_text:
                    cv2.putText(annotated_frame, f"Objects: {object_text}", (10, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # Audio feedback: Put separate sentences into the queue for better pacing
                self.tts_queue.put(full_text)
                    
            except Exception as e:
                print(f"Logic Error: {e}")
            
            self.last_caption_time = current_time

        return annotated_frame

# RTC Configuration for STUN (needed for mobile/internet usage)
rtc_configuration = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

ctx = webrtc_streamer(
    key="scansphere",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=rtc_configuration,
    video_processor_factory=ScanSphereProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

# UI element for the Caption Box
st.markdown("### 📝 Live Caption")
caption_box = st.empty()
caption_box.info("Waiting for video stream...")

# Placeholder for TTS (hidden component)
tts_placeholder = st.empty()

if ctx.state.playing:
    while True:
        try:
            if ctx.video_transformer:
                try:
                    # Get the most recent text from the queue (non-blocking)
                    text_to_speak = ctx.video_transformer.tts_queue.get_nowait()
                    
                    if text_to_speak:
                        # 1. Update the UI Textbox
                        caption_box.markdown(f"> **{text_to_speak}**")
                        
                        # 2. Speak the text (Client-side TTS)
                        # We use a unique ID (timestamp) in the key to force re-render/re-execution
                        js_id = str(time.time())
                        js_code = f"""
                            <script>
                                window.speechSynthesis.cancel(); // Stop previous speech immediately
                                var msg = new SpeechSynthesisUtterance("{text_to_speak}");
                                window.speechSynthesis.speak(msg);
                            </script>
                        """
                        # Correct usage: Render the component into the placeholder
                        with tts_placeholder.container():
                            st.components.v1.html(js_code, height=0, width=0)
                        
                except queue.Empty:
                    pass
            
            # Check periodically
            time.sleep(0.2)
            
        except Exception as e:
            break

st.markdown("""
---
**Note for Mobile Users:**
1. Allow camera permissions when prompted.
2. If the video freezes, reload the page.
3. Audio will play through your device's speakers to read the caption above.
""")
