import cv2
from ultralytics import YOLO
# from google.colab.patches import cv2_imshow

# Load model
model = YOLO("best.pt")

# Read image
image_path = "Crabs 4.webp"
frame = cv2.imread(image_path)

# Run YOLO detection
results = model(frame, conf=0.5)

green_crab_count = 0

for r in results:

    boxes = r.boxes

    if boxes is None:
        continue

    for box in boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        label = model.names[cls]

        if label == "crab":

            green_crab_count += 1

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 3)

            cv2.putText(frame,
                        f"Green Crab {conf:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0,255,0),
                        2)

# Show total count
cv2.putText(frame,
            f"Green Crabs: {green_crab_count}",
            (20,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            3)

# Show result
# cv2_imshow(frame)