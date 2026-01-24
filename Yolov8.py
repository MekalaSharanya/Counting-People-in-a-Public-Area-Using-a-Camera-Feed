import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def detect_and_classify_objects(frame):
    results = model.predict(frame, conf=0.4, verbose=False)
    person_count = 0

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_id = int(box.cls)
        label = results[0].names[class_id]

        if label == "person":
            person_count += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )

    cv2.putText(
        frame, f"People Count: {person_count}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 0, 255), 2
    )

    return frame


def process_video(source, output_path):
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("❌ Unable to open video source")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_frame = detect_and_classify_objects(frame)
        out.write(output_frame)

        cv2.imshow("YOLOv8 People Detection", output_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Enter video path OR type 0 for webcam")
    source_input = input("Source: ").strip()

    if source_input == "0":
        source = 0
    else:
        source = source_input.strip('"')

    output_path = input(
        "Enter output file path (example: C:\\Users\\HP\\Downloads\\output.mp4): "
    ).strip('"')

    process_video(source, output_path)