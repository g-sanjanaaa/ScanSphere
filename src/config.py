import os

class Config:
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    
    # Model Settings
    YOLO_MODEL_PATH = os.path.join(MODELS_DIR, 'yolov8n.pt') # Default to nano model
    BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
    
    # Camera Settings
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    
    # Detection Settings
    CONFIDENCE_THRESHOLD = 0.5
    
    # Application Settings
    CAPTION_INTERVAL = 5.0  # Seconds between captions/speech
