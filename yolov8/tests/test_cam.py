import cv2
import sys

print("Opening webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    sys.exit(1)
    
print("Camera opened successfully.")
ret, frame = cap.read()
if ret:
    print(f"Captured frame shape: {frame.shape}")
else:
    print("Failed to capture frame.")

cap.release()
