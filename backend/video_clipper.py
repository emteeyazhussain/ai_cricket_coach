import cv2
import os

def save_clip(
    video_path,
    start_frame,
    end_frame,
    output_path
):

    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        start_frame
    )

    frame_no = start_frame

    while frame_no <= end_frame:

        ret, frame = cap.read()

        if not ret:
            break

        writer.write(frame)

        frame_no += 1

    writer.release()
    cap.release()

    return output_path