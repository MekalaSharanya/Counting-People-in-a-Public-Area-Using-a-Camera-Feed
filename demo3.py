import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime
model = YOLO("yolov8n.pt")
tracker = DeepSort(
    max_age=30,
    n_init=3,
    max_iou_distance=0.7
)
def detect_and_track(frame):
    results = model.predict(frame, conf=0.4, verbose=False)

    detections = []

    for box in results[0].boxes:
        class_id = int(box.cls)
        label = results[0].names[class_id]

        if label == "person":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], conf, label))

    tracks = tracker.update_tracks(detections, frame=frame)
    unique_people = set()

    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        unique_people.add(track_id)
        l, t, r, b = map(int, track.to_ltrb())
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track_id}", (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Unique People Count: {len(unique_people)}",
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    timestamp = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    cv2.putText(frame, timestamp,
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame
def process_video(input_path, output_path=None):
    # If input_path is "0" (string) or an int, use webcam
    if input_path == "0":
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print("❌ Cannot open video/webcam")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    else:
        out = None

    print("🎬 Processing started... Press 'q' to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_frame = detect_and_track(frame)

        if out:
            out.write(output_frame)

        cv2.imshow("YOLOv8 + DeepSORT", output_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if out:
        out.release()
        print("✅ Output saved to:", output_path)
    cv2.destroyAllWindows()
if __name__ == "__main__":
    input_video = input("Enter input video path or '0' for webcam: ").strip('"')
    save_output = input("Do you want to save the output? (y/n): ").lower() == "y"
    output_video = None
    if save_output:
        output_video = input("Enter output video path: ").strip('"')

    process_video(input_video, output_video)
