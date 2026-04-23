# Real-Time Object-Aware Question Answering (GUI Edition)

This system captures live webcam video, detects objects using **YOLOv8** (via OpenCV DNN module), and answers natural language questions about them **directly on the screen**.

**Key Feature:** Uses OpenCV's native DNN inference with ONNX, so **PyTorch is NOT required**.

## Requirement
- **Target Machine:** MacBook Pro i7 (CPU optimized)
- **Language:** Python 3.x (Compatible with 3.8 - 3.13)
- **Frameworks:** OpenCV, NumPy (No PyTorch/Ultralytics needed)

## Setup

1.  **Clone or Download** this repository.
2.  **Install Dependencies:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

## Usage

Run the main script:
```bash
python3 object_qa.py
```

- **First Run Note:** The script will attempt to download the `yolov8n.onnx` model automatically. If it fails, see Troubleshooting below.

### Controls
Once the video window opens:
- **Type your question** directly on your keyboard. You will see the text appear in the top black bar.
- **Press Enter** to submit the question. The answer will appear below it.
- **Press Backspace** to correct your typing.
- **Press ESC** to quit the application.

**Example Questions:**
- "What objects are visible?"
- "Is there a bottle?"
- "How many persons?"

## Troubleshooting
- **Camera Error:** If you see "Could not open webcam", ensure your terminal (VSCode/Terminal.app) has **camera access** enabled in **System Settings > Privacy & Security > Camera**.
- **Model Download Fail:** Download `yolov8n.onnx` manually [here](https://raw.githubusercontent.com/yoobright/yolo-onnx/master/yolov8n.onnx) and place it in the project folder.
# Real-Time-object-Detection-and-QnA
