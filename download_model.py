import urllib.request
import os
import ssl
import sys

MIRRORS = [
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.onnx",
    "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n.onnx",
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.onnx",
    "https://huggingface.co/SpotLab/YOLOv8Detection/resolve/main/yolov8n.onnx"
]

def download_model(filename="yolov8n.onnx"):
    if os.path.exists(filename):
        print(f"File {filename} already exists.")
        return True

    print(f"Attempting to download {filename}...")
    context = ssl._create_unverified_context()
    
    for url in MIRRORS:
        print(f"Trying {url}...")
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, context=context) as response, open(filename, 'wb') as out_file:
                out_file.write(response.read())
            print(f"Success! Downloaded from {url}")
            return True
        except Exception as e:
            print(f"Failed: {e}")
    
    print("All download attempts failed.")
    return False

if __name__ == "__main__":
    if download_model():
        print("Model is ready.")
        sys.exit(0)
    else:
        print("Error: Could not download model.")
        sys.exit(1)
