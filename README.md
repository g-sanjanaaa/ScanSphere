# ScanSphere

## AI-Powered Visual Scene Recognition and Assistance System

This project is a real-time assistive vision system designed for visually impaired users. It integrates **YOLOv8** for object detection and **BLIP** for image captioning, providing audio feedback via **Text-to-Speech**.

## Project Structure

- `src/`: Source code for the application.
  - `detection.py`: YOLOv8 wrapper.
  - `captioning.py`: BLIP wrapper.
  - `camera.py`: Webcam streaming.
  - `tts.py`: Audio output.
- `models/`: Directory to store trained models.
- `data/`: Dataset directory (if running local validation).
- `notebooks/`: For experimentation.

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Models**:
   - Save your trained YOLOv8 model (e.g., `best.pt` from Kaggle) into the `models/` directory.
   - Update `src/config.py` to point to your specific model file.

3. **Run Application**:
   ```bash
   python main.py
   ```

## Workflow
1. **Train on Kaggle**: Train your YOLOv8 model on the Kaggle notebook using your dataset.
2. **Export**: Download the `best.pt` weights file.
3. **Deploy**: Place `best.pt` in `models/` and run `main.py` locally.
