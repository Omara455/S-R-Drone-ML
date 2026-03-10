import time
import cv2
import requests
from ultralytics import YOLO

# 1. Setup the Webhook and Model
webhook_url = "https://discordapp.com/api/webhooks/1480765317566173405/bahQVb1dgJbhNUajY3e66nKuXNawd9ilmIbO_Csg20eDvsGTgLTHsf0JANInGYINH_ZS"
model = YOLO('best.pt')  # This loads the brain you just downloaded!

# 2. Load the test drone video
video_path = "test_drone_video.mp4" 
cap = cv2.VideoCapture(video_path)

last_alert_time = 0  
cooldown_seconds = 10  # It will wait 10 seconds between sending messages


print("Starting AI Drone Surveillance...")

# 3. Process the video frame-by-frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break # Video has ended
        
    # Run the YOLO AI to detect objects in this exact frame
    results = model(frame)
    
    # Draw the colored boxes and percentages on the screen
    annotated_frame = results[0].plot()
    
    for box in results[0].boxes:
        if box.conf[0] > 0.50: 
            
            # Check if 10 seconds have passed since the last alert
            current_time = time.time()
            if current_time - last_alert_time > cooldown_seconds:
                
                class_name = model.names[int(box.cls[0])]
                confidence = float(box.conf[0]) * 100
                
                message = {
                    "content": f"🚨 URGENT: {class_name.upper()} detected! Confidence: {confidence:.1f}%",
                    "username": "SAR Drone AI"
                }
                headers = {'Content-Type': 'application/json'}
                result = requests.post(webhook_url, json=message, headers=headers)
                
                print(f"Alert sent to Discord: {class_name} detected.")
                
                # Reset the timer so it waits another 10 seconds before sending again
                last_alert_time = current_time

    # 5. Display the live video feed on your screen
    cv2.imshow('SAR Drone AqI Radar', annotated_frame)
    
    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Surveillance ended.")
