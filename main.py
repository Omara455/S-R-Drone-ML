import cv2
from ultralytics import YOLO

# 1. Load the AI Brain
model = YOLO('best.pt')

# 2. Load the test drone video
video_path = "test_drone_video.mp4"
cap = cv2.VideoCapture(video_path)

print("Starting Local AI Drone Surveillance...")

# 3. Process the video frame-by-frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break # Video has ended

    # Run the YOLO AI to detect objects in this exact frame
    results = model(frame)

    # Draw the colored boxes and percentages on the screen
    annotated_frame = results[0].plot()

    # 4. Display the live video feed on your screen
    cv2.imshow('SAR Drone AI Radar', annotated_frame)

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up when finished
cap.release()
cv2.destroyAllWindows()
print("Surveillance ended.")
