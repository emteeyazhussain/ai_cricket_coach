import cv2
from ultralytics import YOLO

# Load pose estimation model
pose_model = YOLO("models/yolov8n-pose.pt")


def run_live_camera():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        # Track keypoints across frames with persistent IDs
        results = pose_model.track(
            frame,
            persist=True,
            verbose=False
        )[0]

        # Draw default keypoints and skeleton on frame
        annotated = results.plot()

        # Calculate and overlay live metrics if keypoints are detected
        if (
            results.keypoints is None
            or len(results.keypoints.xy) == 0
        ):
            person = results.keypoints.xy.cpu().numpy()[0]

            if len(person) > 16:
                left_ankle = person[15]
                right_ankle = person[16]

                stance_width = abs(
                    left_ankle[0] - right_ankle[0]
                )

                # Overlay stance metric on webcam feedback feed
                cv2.putText(
                    annotated,
                    f"Stance: {int(stance_width)}",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        cv2.imshow(
            "AI Cricket Coach",
            annotated
        )

        # Press 'q' to quit live stream
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live_camera()