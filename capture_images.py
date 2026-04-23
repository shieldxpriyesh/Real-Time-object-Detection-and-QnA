import cv2
import os
import time

def capture_images(class_name, num_images=50):
    save_dir = f"dataset/{class_name}"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print(f"--- Data Collection for '{class_name}' ---")
    print(f"Press 'c' to capture an image.")
    print(f"Press 'q' to quit.")
    
    count = 0
    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        cv2.putText(frame, f"Captured: {count}/{num_images}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Capture", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            img_path = os.path.join(save_dir, f"{class_name}_{int(time.time())}.jpg")
            cv2.imwrite(img_path, frame)
            print(f"Saved {img_path}")
            count += 1
            # Visual feedback
            cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (255, 255, 255), 10)
            cv2.imshow("Capture", frame)
            cv2.waitKey(100)
            
    cap.release()
    cv2.destroyAllWindows()
    print(f"Finished! Saved {count} images to {save_dir}")

if __name__ == "__main__":
    name = input("Enter the name of the object you want to train (e.g., wallet): ")
    if name:
        capture_images(name)
