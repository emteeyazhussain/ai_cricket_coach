from ultralytics import YOLO

model = YOLO(
    "models/yolov8n.pt"
)

def track_players(frame):

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    return results[0]