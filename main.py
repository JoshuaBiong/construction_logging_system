# main.py
import cv2
from ultralytics import YOLO
import csv
import os
from datetime import datetime

# ----------------------------
# CONFIGURATION
# ----------------------------
MODEL_PATH = 'yolov8n.pt'          # Pre-trained COCO model (placeholder)
CONFIDENCE_THRESHOLD = 0.6
LOG_FILE = 'delivery_log.csv'
SNAPSHOT_DIR = 'logs'

# Map plausible COCO classes to construction materials (for demo)
CLASS_MAPPING = {
    'backpack': 'cement',
    'suitcase': 'cement',
    'handbag': 'cement',
    'sports ball': 'steel',
    'frisbee': 'steel',
    'bottle': 'lumber',
    'cup': 'lumber',
    'vase': 'lumber'
}

# Setup
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Load model
print("Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)
print("Model loaded.")

# Initialize CSV with guaranteed correct header
header = ['Timestamp', 'Material_Type', 'Confidence', 'Image_Path']
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
    print(f"Created log file: {LOG_FILE}")
else:
    # Validate header
    with open(LOG_FILE, 'r', newline='', encoding='utf-8') as f:
        first_line = f.readline().strip()
        if first_line != ','.join(header):
            print("[WARNING] Header mismatch. Overwriting log file.")
            with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(header)

# Open log file for appending
csv_file = open(LOG_FILE, 'a', newline='', encoding='utf-8')
csv_writer = csv.writer(csv_file)

# Start camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Cannot open camera.")
    exit()

print("Starting real-time material detection. Press 'q' to quit.")
print("⚠️  Using COCO model as placeholder. For true cement/steel/lumber detection, use a custom model.")

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Failed to grab frame.")
        break

    results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            raw_class = model.names[cls_id]
            material = CLASS_MAPPING.get(raw_class, raw_class)

            # Save snapshot
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            img_filename = f"{material}_{timestamp_str}.jpg"
            img_path = os.path.join(SNAPSHOT_DIR, img_filename)
            cropped = frame[y1:y2, x1:x2]
            if cropped.size > 0:
                cv2.imwrite(img_path, cropped)

            # Log
            full_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            csv_writer.writerow([full_timestamp, material, f"{conf:.3f}", img_path])
            csv_file.flush()

            # Draw
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{material} ({conf:.2f})", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Construction Material Logger", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
csv_file.close()
cap.release()
cv2.destroyAllWindows()
print("System stopped. Logs saved to delivery_log.csv")