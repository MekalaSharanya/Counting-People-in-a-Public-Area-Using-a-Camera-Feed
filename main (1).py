import cv2
import numpy as np
import time
import os
import logging
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from imutils.video import FPS
import firebase_admin
from firebase_admin import credentials, firestore


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_PATH = os.path.join(BASE_DIR, "serviceAccountKey.json")

try:
    if not firebase_admin._apps:
        cred = credentials.Certificate(KEY_PATH)
        firebase_admin.initialize_app(cred)
    db = firestore.client()
    logger.info("Firebase initialized")
except Exception as e:
    logger.error(f"Firebase error: {e}")
    exit(1)


model = YOLO("yolov8n.pt")  
from tkinter import Tk, filedialog

Tk().withdraw()
VIDEO_PATH = filedialog.askopenfilename(
    title="Select Video",
    filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
)

if not VIDEO_PATH:
    print("No video selected")
    exit(1)

cap = cv2.VideoCapture(VIDEO_PATH)


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    logger.error("Video not opened")
    exit(1)

class TrackableObject:
    def __init__(self, objectID, centroid):
        self.objectID = objectID
        self.centroids = [centroid]
        self.counted = False


def update_firestore(entered, exited, inside):
    data = {
        "entered": entered,
        "exited": exited,
        "inside": inside,
        "timestamp": firestore.SERVER_TIMESTAMP
    }
    db.collection("people_counter").document("live").set(data)
    db.collection("people_counter_history").add(data)
    logger.info(f"Firestore | IN:{entered} OUT:{exited} INSIDE:{inside}")

def people_counter():
    tracker = DeepSort(max_age=30)
    trackableObjects = {}

    entered = 0
    exited = 0
    frame_id = 0

    fps = FPS().start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1

 
        if frame_id % 3 != 0:
            continue

      
        frame = cv2.resize(frame, (640, 360))
        H, W = frame.shape[:2]

        results = model.predict(frame, conf=0.5, verbose=False)

        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                if int(box.cls[0]) == 0:  
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append(
                        ([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), "person")
                    )

        tracks = tracker.update_tracks(detections, frame=frame)


        line_y = H // 2
        cv2.line(frame, (0, line_y), (W, line_y), (0, 0, 255), 2)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            l, t, r, b = map(int, track.to_ltrb())
            centroid = ((l + r) // 2, (t + b) // 2)

            to = trackableObjects.get(track_id)
            if to is None:
                to = TrackableObject(track_id, centroid)
            else:
                direction = centroid[1] - np.mean([c[1] for c in to.centroids])
                to.centroids.append(centroid)

                if not to.counted:
                    if direction > 0 and centroid[1] > line_y:
                        entered += 1
                        to.counted = True
                    elif direction < 0 and centroid[1] < line_y:
                        exited += 1
                        to.counted = True

            trackableObjects[track_id] = to

            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
            cv2.circle(frame, centroid, 4, (255, 255, 255), -1)
            cv2.putText(frame, f"ID {track_id}", (l, t - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        inside = entered - exited

        cv2.putText(frame, f"Entered: {entered}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Exited: {exited}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"Inside: {inside}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


        if frame_id % 100 == 0:
            update_firestore(entered, exited, inside)

        cv2.imshow("People Entry Exit Counter", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

        fps.update()

    update_firestore(entered, exited, inside)

    cap.release()
    cv2.destroyAllWindows()
    fps.stop()
    logger.info(f"FPS: {fps.fps():.2f}")


if __name__ == "__main__":
    people_counter()
