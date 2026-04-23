import cv2
import sys
import time
import numpy as np
import os
import urllib.request
import ssl
from collections import Counter

# COCO Class Names (80 classes)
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

class ObjectDetector:
    def __init__(self):
        self.models = []
        # Standard Model
        self.load_model("yolov8n.onnx", CLASSES)
        
        # Custom Model (Optional)
        if os.path.exists("custom_model.onnx") and os.path.exists("custom_classes.txt"):
            custom_classes = self.load_custom_classes("custom_classes.txt")
            if custom_classes:
                self.load_model("custom_model.onnx", custom_classes)
            else:
                print("custom_classes.txt is empty. Custom model not loaded.")
        elif os.path.exists("custom_model.onnx"):
            print("Found custom_model.onnx but missing custom_classes.txt. Please create it.")

    def load_custom_classes(self, path):
        try:
            with open(path, 'r') as f:
                return [line.strip() for line in f.readlines() if line.strip() and not line.startswith('#')]
        except Exception as e:
            print(f"Error loading custom classes: {e}")
            return []

    def load_model(self, path, classes):
        self.ensure_model_exists(path)
        print(f"Loading model from {path}...")
        try:
            net = cv2.dnn.readNetFromONNX(path)
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.models.append({
                "net": net,
                "classes": classes,
                "name": path
            })
            print(f"Model {path} loaded successfully.")
        except Exception as e:
            print(f"Error loading model {path}: {e}")

    def ensure_model_exists(self, path):
        # Only download standardized yolov8n.onnx
        if path == "yolov8n.onnx" and not os.path.exists(path):
            print(f"Model {path} not found.")
            url = "https://raw.githubusercontent.com/yoobright/yolo-onnx/master/yolov8n.onnx"
            print(f"Downloading from {url}...")
            try:
                context = ssl._create_unverified_context()
                with urllib.request.urlopen(url, context=context) as response, open(path, 'wb') as out_file:
                    out_file.write(response.read())
                print("Download complete.")
            except Exception as e:
                print(f"Failed to download model: {e}")

    def detect(self, frame):
        """
        Run detection on a frame using all loaded models.
        """
        all_boxes = []
        all_confidences = []
        all_class_ids = []
        all_class_names = [] # To map back after NMS

        # Prepare input once if possible, but models might crave different sizes. 
        # For now, assume all are 640x640 trained YOLOv8.
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (640, 640), swapRB=True, crop=False)
        
        image_h, image_w, _ = frame.shape
        x_factor = image_w / 640
        y_factor = image_h / 640

        for model_config in self.models:
            net = model_config["net"]
            classes = model_config["classes"]
            
            net.setInput(blob)
            outputs = net.forward()
            
            # Post-process
            outputs = outputs[0].transpose()
            
            scores = outputs[:, 4:]
            max_scores = np.max(scores, axis=1)
            argmax_indices = np.argmax(scores, axis=1)
            
            mask = max_scores >= 0.25
            
            filtered_outputs = outputs[mask]
            filtered_scores = max_scores[mask]
            filtered_class_ids = argmax_indices[mask]
            
            for i, row in enumerate(filtered_outputs):
                cx, cy, w, h = row[:4]
                left = int((cx - w/2) * x_factor)
                top = int((cy - h/2) * y_factor)
                width = int(w * x_factor)
                height = int(h * y_factor)
                
                all_boxes.append([left, top, width, height])
                all_confidences.append(float(filtered_scores[i]))
                all_class_ids.append(int(filtered_class_ids[i]))
                # We need to store the actual class name because IDs might conflict between models
                # (e.g. ID 0 in Model A is 'person', ID 0 in Model B is 'wallet')
                if int(filtered_class_ids[i]) < len(classes):
                    all_class_names.append(classes[int(filtered_class_ids[i])])
                else:
                    all_class_names.append("unknown")

        # Global NMS to remove redundant boxes from overlapping models
        indices = cv2.dnn.NMSBoxes(all_boxes, all_confidences, 0.25, 0.45)
        
        detected_objects = []
        
        if len(indices) > 0:
            if isinstance(indices, tuple):
               indices = indices[0]
               
            for i in indices.flatten():
                box = all_boxes[i]
                left, top, width, height = box[0], box[1], box[2], box[3]
                
                label = all_class_names[i]
                conf = all_confidences[i]
                detect_str = f"{label} {conf:.2f}"
                detected_objects.append(label)
                
                # Color (hash based on label string to keep it consistent)
                np.random.seed(hash(label) % 255)
                color = tuple(np.random.randint(0, 255, 3).tolist())
                
                cv2.rectangle(frame, (left, top), (left + width, top + height), color, 2)
                
                text_y = top - 10 if top - 10 > 100 else top + 20
                cv2.putText(frame, detect_str, (left, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        counts = Counter(detected_objects)
        return frame, counts

# Category Mappings for NLP
CATEGORY_MAP = {
    "fruit": ["banana", "apple", "orange"],
    "fruits": ["banana", "apple", "orange"],
    "food": ["banana", "apple", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "sandwich","cucumber", "carrot"],
    "vehicle": ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    "vehicles": ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    "animal": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "animals": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "furniture": ["chair", "couch", "bed", "dining table", "toilet"],
    "electronic": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "refrigerator"],
    "electronics": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "refrigerator"],
    "kitchen": ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "sink"],
    "sports": ["cricketball","frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket"]
}

class QAEngine:
    def answer_question(self, question, current_counts):
        """
        Generates an answer based on the current object counts.
        """
        q = question.lower().strip()
        
        if not current_counts:
            # Check if network is loaded, implying model issue if valid frame but no detections?
            # actually "no objects" is a valid state.
            return "No objects currently detected."

        if "what objects" in q or "what is visible" in q or "what is present" in q:
            items = []
            for obj, count in current_counts.items():
                items.append(f"{count} {obj}{'s' if count > 1 else ''}")
            return "I can see: " + ", ".join(items) + "."

        if "is there a" in q or "do you see a" in q or "are there" in q:
            target = q.replace("is there a ", "").replace("do you see a ", "").replace("are there ", "").replace("?", "").strip()
            if target.startswith("an "): target = target[3:]
            if target.startswith("a "): target = target[2:]
            if target.startswith("any "): target = target[4:]
            
            # Check for direct object
            count = 0
            found_obj = None
            
            # 1. Direct Match
            for obj in current_counts:
                if target in obj: 
                    count = current_counts[obj]
                    found_obj = obj
                    break
            
            # 2. Category Match
            if count == 0 and target in CATEGORY_MAP:
                sub_items = CATEGORY_MAP[target]
                found_items = []
                for item in sub_items:
                    for obj in current_counts:
                        if item in obj:
                            count += current_counts[obj]
                            found_items.append(f"{current_counts[obj]} {obj}")
                
                if count > 0:
                     return f"Yes, there are {count} {target} ({', '.join(found_items)})."

            if count > 0:
                return f"Yes, there is {count} {found_obj}{'s' if count > 1 else ''}."
            else:
                return f"No, I don't see any {target}."

        if "how many" in q:
            target = q.replace("how many ", "").replace(" are there", "").replace("?", "").strip()
            if target.endswith("s") and target not in CATEGORY_MAP: target = target[:-1] # simple de-pluralize
            if target.startswith("a "): target = target[2:]
            if target.startswith("an "): target = target[3:]

            count = 0
            found_obj = None
            
            # 1. Direct Match
            for obj in current_counts:
                if target in obj:
                    count = current_counts[obj]
                    found_obj = obj
                    break
            
            # 2. Category Match
            if count == 0 and target in CATEGORY_MAP:
                sub_items = CATEGORY_MAP[target]
                found_items = []
                for item in sub_items:
                    for obj in current_counts:
                        if item in obj:
                            count += current_counts[obj]
                            found_items.append(f"{current_counts[obj]} {obj}")
                
                if count > 0:
                    return f"There are {count} {target} ({', '.join(found_items)})."
                else:
                    return f"There are 0 {target}."

            if count > 0:
                return f"There are {count} {found_obj}{'s' if count > 1 else ''}."
            else:
                return f"There are 0 {target}s."

        return "Try 'What is present?', 'Is there a ...?', 'How many ...?'"

def draw_ui(frame, current_question, current_answer):
    """
    Draws a black UI bar at the top with the Question and Answer.
    """
    height, width, _ = frame.shape
    # UI Bar Height
    bar_height = 80
    
    # Draw black rectangle
    cv2.rectangle(frame, (0, 0), (width, bar_height), (0, 0, 0), -1)
    
    # Text settings
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    color_q = (0, 255, 255) # Yellow for Question
    color_a = (0, 255, 0)   # Green for Answer
    thickness = 2
    
    # Draw Question
    q_text = f"Q: {current_question}_" # Add cursor
    cv2.putText(frame, q_text, (10, 30), font, font_scale, color_q, thickness)
    
    # Draw Answer
    a_text = f"A: {current_answer}"
    cv2.putText(frame, a_text, (10, 65), font, font_scale, color_a, thickness)

    return frame

def main():
    # Initialize
    detector = ObjectDetector()
    qa_engine = QAEngine()
    
    # Start Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        print("Suggestion: Check if your terminal/IDE has camera permissions in System Settings > Privacy & Security > Camera.")
        return

    print("\n--- QA System Ready ---")
    print("Type directly in the video window.")
    print("Press 'Enter' to submit, 'Backspace' to delete.")
    print("Press 'ESC' to quit.")

    current_question = ""
    current_answer = ""
    
    # To handle typing, we need a small delay logic or key map
    # OpenCV waitKey returns different codes based on OS.
    # ASCII mapping usually works for basic chars.

    running = True
    while running:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Flip frame horizontally for mirror effect (more natural for UI interaction)
        frame = cv2.flip(frame, 1)

        # Detection
        detect_frame = frame.copy() # Run detection on clean frame (or same frame)
        annotated_frame, counts = detector.detect(detect_frame)

        # Draw UI
        final_frame = draw_ui(annotated_frame, current_question, current_answer)

        # Show
        cv2.imshow("Real-Time Object QA", final_frame)

        # Input Handling
        key = cv2.waitKey(1) & 0xFF

        if key == 27: # ESC
            break
        elif key == 13: # Enter
            if len(current_question) > 0:
                current_answer = qa_engine.answer_question(current_question, counts)
                current_question = "" # Reset question after answer? Or keep it? keeping it empty makes sense.
        elif key == 8 or key == 127: # Backspace (8 on windows/linux, 127 commonly on mac)
            current_question = current_question[:-1]
        elif 32 <= key <= 126: # Printable ASCII
            # Limit length
            if len(current_question) < 50:
                current_question += chr(key)
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Program exited.")
    sys.exit(0)

if __name__ == "__main__":
    main()
