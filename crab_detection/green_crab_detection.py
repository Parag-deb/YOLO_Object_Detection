import cv2
from ultralytics import YOLO

# ===============================
# LOAD TRAINED MODEL
# ===============================
model = YOLO("my_model/train/weights//best.pt")   # path to your trained model

# ===============================
# OPEN CAMERA
# ===============================
cap = cv2.VideoCapture(0)   # change to your ROV camera index if needed

if not cap.isOpened():
    print("Error: Camera not found")
    exit()

print("Press 'q' to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    # ===============================
    # RUN YOLO DETECTION
    # ===============================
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

            # ===============================
            # DETECT ONLY GREEN CRABS
            # ===============================
            if label == "crab":

                green_crab_count += 1

                # Draw bounding box
                cv2.rectangle(frame,
                              (x1, y1),
                              (x2, y2),
                              (0,255,0),
                              3)

                # Label
                cv2.putText(frame,
                            f"Green Crab {conf:.2f}",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0,255,0),
                            2)

    # ===============================
    # DISPLAY TOTAL COUNT
    # ===============================
    cv2.putText(frame,
                f"Green Crabs: {green_crab_count}",
                (20,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0,255,0),
                3)

    # ===============================
    # SHOW VIDEO
    # ===============================
    cv2.imshow("ROV Crab Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()