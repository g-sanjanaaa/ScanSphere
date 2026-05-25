import logging
import cv2

def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    return logging.getLogger("ScanSphere")

def draw_detections(frame, results):
    # This is a basic wrapper. YOLOv8 results objects have a .plot() method which is very convenient.
    # But for custom drawing we can iterate through results.
    annotated_frame = results[0].plot()
    return annotated_frame
