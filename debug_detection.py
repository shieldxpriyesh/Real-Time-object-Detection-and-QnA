import cv2
import numpy as np
import sys

def debug_detection():
    model_path = "yolov8n.onnx"
    print(f"Loading model: {model_path}")
    
    try:
        net = cv2.dnn.readNetFromONNX(model_path)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("Model loaded.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    print("Capturing frame...")
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Failed to read frame.")
        return

    print(f"Frame shape: {frame.shape}")
    
    # Preprocess
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    
    print("Running forward pass...")
    outputs = net.forward()
    print(f"Output shape: {outputs.shape}")
    
    # YOLOv8 output is usually (1, 84, 8400) -> (Batch, 4 box + 80 classes, Anchors)
    # We transpose to (8400, 84)
    det_output = outputs[0].transpose()
    print(f"Transposed shape: {det_output.shape}")
    
    # Check max confidence
    scores = det_output[:, 4:] # classes start at index 4
    max_scores = np.max(scores, axis=1)
    argmax_indices = np.argmax(scores, axis=1)
    
    print(f"Max confidence in entire output: {np.max(max_scores):.4f}")
    print(f"Average confidence: {np.mean(max_scores):.4f}")
    
    # Threshold check
    threshold = 0.25 # Lower threshold for debugging
    mask = max_scores >= threshold
    print(f"Detections > {threshold}: {np.sum(mask)}")
    
    if np.sum(mask) > 0:
        filtered_scores = max_scores[mask]
        filtered_class_ids = argmax_indices[mask]
        
        # Print top 5
        indices = np.argsort(filtered_scores)[::-1][:5]
        print("\nTop 5 detections (pre-NMS):")
        for i in indices:
            print(f"Class ID: {filtered_class_ids[i]}, Score: {filtered_scores[i]:.4f}")
            
    # Check if classes make sense
    CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"
    ]
    
    if np.sum(mask) > 0:
        top_idx = np.argmax(filtered_scores)
        class_id = filtered_class_ids[top_idx]
        print(f"\nTop detection is: {CLASSES[class_id]} ({filtered_scores[top_idx]:.2f})")

if __name__ == "__main__":
    debug_detection()
