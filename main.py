import cv2
import argparse
import time
from src.camera import WebcamStream
from src.detection import YOLOv8Detector
from src.captioning import BLIPCaptioner
from src.tts import TextToSpeech
from src.utils import draw_detections, setup_logging
from src.config import Config

def main():
    parser = argparse.ArgumentParser(description="ScanSphere: AI-Powered Assistance System")
    parser.add_argument("--source", type=int, default=0, help="Webcam source index")
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("Starting ScanSphere...")

    # Initialize components
    try:
        camera = WebcamStream(src=args.source).start()
        
        # Use simple string 'yolov8n.pt' to allow auto-download if file missing at specific path
        # or use Config.YOLO_MODEL_PATH if you are sure it exists.
        # For robustness, we try to use the configured path, but fallback to 'yolov8n.pt' if not found?
        # Actually simplest is to stick to what we configured, but let's assume user might not have it yet.
        # Ultralytics handles 'yolov8n.pt' by downloading it. 
        detector = YOLOv8Detector(model_path=Config.YOLO_MODEL_PATH)
        
        captioner = BLIPCaptioner(model_name=Config.BLIP_MODEL_NAME)
        tts = TextToSpeech()
        
        logger.info("All components initialized successfully.")
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        return

    last_caption_time = 0

    try:
        while True:
            frame = camera.read()
            if frame is None:
                break

            # 1. Object Detection
            # YOLOv8 returns a list of results
            detections = detector.detect(frame)

            # 2. Visualization
            output_frame = draw_detections(frame, detections)
            
            # 3. Captioning & TTS (Rate Limited)
            current_time = time.time()
            if (current_time - last_caption_time) > Config.CAPTION_INTERVAL:
                # Basic logic: If objects detected, generate caption for the whole frame (or crop)
                # For this MVP, we caption the whole frame to get scene context
                # Note: Running BLIP on CPU might lag the video slightly.
                
                # We can run this in a thread if it blocks too much.
                try:
                    # Convert BGR (OpenCV) to RGB (PIL)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    from PIL import Image
                    pil_image = Image.fromarray(rgb_frame)
                    
                    caption = captioner.generate_caption(pil_image)
                    logger.info(f"Generated Caption: {caption}")
                    
                    # Speak the caption
                    tts.speak(caption)
                    
                    last_caption_time = current_time
                except Exception as e:
                    logger.error(f"Captioning error: {e}")

            # 4. Display
            cv2.imshow("ScanSphere", output_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        logger.info("Stopping...")
    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
