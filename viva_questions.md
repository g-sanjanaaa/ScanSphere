# Research-Level Viva Questions & Answers
## Project: ScanSphere (AI-Powered Visual Scene Recognition)

### 1. Model Architecture & Selection

**Q1: Why did you choose YOLOv8 over previous versions (v5, v7) or other architectures like Faster R-CNN?**
*   **Answer**: YOLOv8 (You Only Look Once) was selected for its superior trade-off between **speed and accuracy**, which is critical for a real-time assistive device. Unlike two-stage detectors like Faster R-CNN which are accurate but slow (often <10 FPS), YOLOv8 is a single-stage detector capable of real-time inference. Compared to v5/v7, YOLOv8 introduces an **anchor-free detection** head, which simplifies the training pipeline and improves generalization by eliminating the need for manual anchor box tuning. It also utilizes the **C2f module** (Cross-Stage Partial Bottleneck with two convolutions) for better gradient flow.

**Q2: Can you explain the difference between the Object Detection (YOLO) and Image Captioning (BLIP) components in your pipeline?**
*   **Answer**: 
    *   **YOLOv8** acts as the **"Fast Pathway"**: It localizes and classifies specific learned objects (e.g., "chair", "person") with high frequency (30+ FPS), providing immediate obstacle avoidance cues.
    *   **BLIP** (Bootstrapping Language-Image Pre-training) acts as the **"Slow Pathway"**: It provides a holistic semantic understanding of the scene (e.g., "A man sitting on a chair in a park").
    *   This hybrid approach mimics human vision, where we have rapid reflex recognition and slower, more detailed scene analysis.

**Q3: What specific architecture does BLIP use?**
*   **Answer**: BLIP utilizes a **Vision Transformer (ViT)** as an image encoder and a **Transformer-based text decoder**. It effectively bridges the modality gap between vision and language using a Multimodal Mixture of Encoder-Decoder (MED) architecture. The model is pre-trained on large-scale noisy image-text pairs and fine-tuned to generate coherent captions.

### 2. Deep Learning Concepts

**Q4: In YOLOv8, what does "Anchor-Free" mean and why is it beneficial?**
*   **Answer**: Traditional detectors (like YOLOv3/v4 or Faster R-CNN) rely on predefined "anchor boxes" of various aspect ratios to predict object bounding boxes. This requires hyperparameter tuning (clustering dataset box sizes).
*   **YOLOv8 is anchor-free**: It predicts the center of an object and the distance to the four boundaries directly. This reduces the number of box predictions, speeds up Non-Maximum Suppression (NMS), and makes the model more robust to objects with unusual shapes or aspect ratios that weren't well-represented in the anchor definitions.

**Q5: How do you handle the "Class Imbalance" problem during training (e.g., many backgrounds, few objects)?**
*   **Answer**: YOLOv8 addresses this implicitly through its loss functions. It typically uses **Task Aligned Assigner** for positive sample selection and **Distribution Focal Loss (DFL)** to refine box boundaries. The Focal Loss component specifically down-weights easy negatives (background) and focuses learning on hard examples, preventing the vast number of background samples from overwhelming the gradient.

**Q6: What loss functions are used in your object detection model?**
*   **Answer**: YOLOv8 typically uses a composite loss:
    1.  **CIoU (Complete IoU) Loss** or **GIoU Loss** for regression (bounding box accuracy), which considers overlap, center distance, and aspect ratio consistency.
    2.  **BCE (Binary Cross Entropy)** for classification probability.
    3.  **DFL (Distribution Focal Loss)** for refining the box regression predictions.

### 3. System Design & Real-Time Constraints

**Q7: Your system runs two heavy models. How do you manage the latency difference between YOLO (fast) and BLIP (slow)?**
*   **Answer**: I implemented an **asynchronous/rate-limited** scheduling strategy. 
    *   The YOLO detector runs on every frame to ensure immediate responsiveness. 
    *   The BLIP captioner, which is computationally expensive (high inference time), is executed only at specific intervals (e.g., every `Config.CAPTION_INTERVAL` seconds). 
    *   Ideally, these should run in separate threads or processes so the heavy BLIP inference does not block the main video loop, preventing the "freezing" of the visual stream during caption generation.

**Q8: If you deploy this to an edge device (like Raspberry Pi), what optimizations would you perform?**
*   **Answer**:
    1.  **Quantization**: Convert models to **FP16** (half precision) or **INT8** using TensorRT or ONNX Runtime to reduce memory footprint and increase inference speed.
    2.  **Model Pruning**: Remove redundant connections in the neural network.
    3.  **Smaller Backbones**: Switch to `yolov8n` (nano) if not already used, or use MobileNet-based backbones for the captioning model.
    4.  **Hardware Acceleration**: Utilize edge accelerators like Google Coral (TPU) or NVIDIA Jetson (GPU).

### 4. Evaluation & Metrics

**Q9: How do you quantitatively evaluate the performance of your Object Detection model?**
*   **Answer**: I use **mAP (mean Average Precision)**.
    *   **mAP@0.5**: The average precision calculated at an Intersection over Union (IoU) threshold of 0.5.
    *   **mAP@0.5:0.95**: The average of mAP calculated at steps from 0.5 to 0.95 IoU. This is a stricter metric rewarding high localization accuracy.
    *   **Recall**: The ability to find all relevant objects (crucial for safety—missing an obstacle is bad).
    *   **FPS**: Frames Per Second to measure real-time capability.

**Q10: How would you evaluate the quality of the generated captions?**
*   **Answer**: Captioning is evaluated using NLP metrics such as:
    *   **BLEU (Bilingual Evaluation Understudy)**: Measures n-gram overlap between generated and reference captions.
    *   **METEOR**: Considers synonyms and stemming, correlating better with human judgment.
    *   **CIDEr**: Weighs n-grams by TF-IDF, specifically designed for image captioning.
    *   **SPICE**: Uses scene graphs to evaluate semantic propositional content.

### 5. Future Scope & Limitations

**Q11: What are the main limitations of your current approach?**
*   **Answer**:
    1.  **Occlusion**: YOLO might fail if objects are heavily overlapping.
    2.  **Latency**: The captioning lag might describe a scene that has already changed (e.g., a car that has passed by).
    3.  **Lighting**: Standard RGB models fail in low light; thermal or IR sensors would be needed for night assistance.
    4.  **Depth**: The current system is 2D; it lacks depth estimation to tell the user *how far* an object is, which is critical for navigation.

**Q12: How would you add "Depth Perception" to this project without adding hardware (LiDAR)?**
*   **Answer**: We could integrate **Monocular Depth Estimated models** (like MiDaS or Depth Anything). These models predict a depth map from a single RGB image. By combining the YOLO bounding box center with the corresponding value in the predicted depth map, we can estimate the relative distance of the object and announce "Person, 2 meters ahead."

### 6. Dataset & Training Pipeline

**Q13: What is "Transfer Learning" and did you use it?**
*   **Answer**: Yes, I used Transfer Learning. Instead of training YOLOv8 from scratch (which requires millions of images and massive compute), I started with **`yolov8n.pt` weights pre-trained on the COCO dataset**. The model already knows how to extract features (edges, textures, shapes). I then **fine-tuned** the final detection layers on my specific dataset. This allows for faster convergence (training in epochs instead of weeks) and high accuracy even with a smaller dataset.

**Q14: Explain your dataset structure and preprocessing steps.**
*   **Answer**: 
    *   **Structure**: The dataset standard follows the YOLO format: `images/` (train/val) and `labels/` (train/val), where labels are `.txt` files containing class ID and normalized coordinates (`class_id x_center y_center width height`).
    *   **Preprocessing**: All images are resized to the model's input size (typically 640x640) and normalized (pixel values 0-255 scaled to 0-1).
    *   **Augmentation**: I applied augmentations like Mosaic (stitching 4 training images), random flipping, and color jitter to improve robustness and prevent overfitting.

### 7. Code Implementation Logic (`main.py`)

**Q15: Why do you convert the frame from BGR to RGB before passing it to the BLIP model?**
*   **Answer**: OpenCV reads images in **BGR** (Blue-Green-Red) format by default. However, most deep learning models (including PyTorch-based BLIP processors) and the `PIL` library expect images in **RGB** format. Passing a BGR image would result in incorrect color channels (e.g., a red apple looking blue), confusing the model and leading to incorrect captions.
    *   Code Ref: `rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`

**Q16: How does your exception handling work in the main loop? (Robustness)**
*   **Answer**: The system uses a `try-except` block inside the main loop. If a runtime error occurs (e.g., captioning failure), it is caught and logged (`logger.error`), preventing the entire application from crashing. This ensures the critical safety features (like the continuous video feed) remain active even if the non-critical feature (captioning) fails momentarily.

### 8. Ethical & Social Impact

**Q17: What are the privacy implications of a camera-based assistive device?**
*   **Answer**: Continuously recording video in public spaces raises privacy concerns. To mitigate this:
    1.  **Local Processing**: All inference is done **on-device** (Edge Computing). No video feed is uploaded to the cloud, ensuring user data ownership.
    2.  **No Storage**: The system processes frames in volatile memory (RAM) and discards them immediately after inference; no video history is saved to disk.
    3.  **Data Minimization**: We only extract metadata (object labels, captions) rather than storing raw visual data.

Accuracy measures overall correctness (correct/total). Precision measures accuracy of positive predictions (true positives/all predicted positives), key for minimizing false positives (e.g., spam detection). Recall measures ability to find all positive instances (true positives/all actual positives), crucial for minimizing false negatives (e.g., disease detection)
