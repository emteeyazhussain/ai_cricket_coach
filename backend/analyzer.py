import os
import cv2
import numpy as np

from ultralytics import YOLO

from backend.technique_analyzer import calculate_angle
from backend.shot_classifier import predict_shot
from backend.tracker import track_players
from backend.session_manager import save_session
from backend.video_clipper import save_clip

# Load pose model once
pose_model = YOLO("models/yolov8n-pose.pt")


def analyze_video(video_path):

    cap = cv2.VideoCapture(video_path)

    print("Video Path:", video_path)
    print("Video Open:", cap.isOpened())

    frame_count = 0

    previous_nose = None
    head_movements = []

    previous_wrist = None
    swing_speeds = []

    stride_lengths = []
    first_ankle_x = None

    sequence_buffer = []
    wrist_positions = []

    last_valid_frame = None

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Track players per frame
        tracked = track_players(frame)

        if tracked.boxes is not None and tracked.boxes.id is not None:
            ids = tracked.boxes.id.cpu().numpy()
            print("IDs:", ids)

        frame_count += 1

        print("Frame:", frame_count)

        last_valid_frame = frame.copy()

        results = pose_model.predict(
            frame,
            conf=0.25,
            verbose=False
        )[0]

        if (
            results.keypoints is None
            or len(results.keypoints.xy) == 0
        ):
            continue

        person = (
            results.keypoints.xy
            .cpu()
            .numpy()[0]
        )

        print("Person Shape:", person.shape)
        print("Flatten Shape:", person.flatten().shape)

        right_wrist = person[10]
        wrist_positions.append(right_wrist)

        nose = person[0]
        wrist = person[10]
        left_ankle = person[15]

        elbow_angle = calculate_angle(
            person[6],
            person[8],
            person[10]
        )

        knee_angle = calculate_angle(
            person[12],
            person[14],
            person[16]
        )

        shoulder_angle = calculate_angle(
            person[5],
            person[6],
            person[8]
        )

        # Normalized feature construction
        h, w = frame.shape[:2]
        normalized_person = person.copy()
        normalized_person[:, 0] /= w
        normalized_person[:, 1] /= h

        features = np.concatenate([
            normalized_person.flatten(),
            [
                elbow_angle / 180.0,
                knee_angle / 180.0,
                shoulder_angle / 180.0
            ]
        ])

        # Diagnostic Prints
        print("Feature Shape:", features.shape)
        print("Min:", features.min())
        print("Max:", features.max())

        sequence_buffer.append(features)

        if first_ankle_x is None:
            first_ankle_x = left_ankle[0]

        stride = abs(left_ankle[0] - first_ankle_x)
        stride_lengths.append(stride)

        if previous_nose is not None:
            movement = np.sqrt(
                (nose[0] - previous_nose[0]) ** 2
                + (nose[1] - previous_nose[1]) ** 2
            )
            head_movements.append(movement)

        previous_nose = nose

        if previous_wrist is not None:
            dx = wrist[0] - previous_wrist[0]
            dy = wrist[1] - previous_wrist[1]
            speed = np.sqrt(dx**2 + dy**2)
            swing_speeds.append(speed)

        previous_wrist = wrist

    cap.release()

    print("Sequence Length:", len(sequence_buffer))

    if frame_count == 0:
        return {"error": "No frames found"}

    if last_valid_frame is None:
        return {"error": "No valid frame found"}

    # ---------------------------
    # Calculate Wrist Speeds & Peak
    # ---------------------------

    speeds = []
    for i in range(1, len(wrist_positions)):
        speed = np.linalg.norm(
            wrist_positions[i] - wrist_positions[i - 1]
        )
        speeds.append(speed)

    if len(speeds) > 0:
        peak_idx = np.argmax(speeds)
    else:
        peak_idx = 0

    print("Peak Swing Frame:", peak_idx)

    # ---------------------------
    # GRU Shot Classification Around Peak
    # ---------------------------

    shot_name = "Unknown"
    confidence = 0.0

    if len(sequence_buffer) > 0:

        start = max(0, peak_idx - 15)
        end = min(len(sequence_buffer), peak_idx + 15)
        sequence = np.array(sequence_buffer[start:end])

        if len(sequence) < 30:
            pad = np.repeat(
                sequence[-1][None, :],
                30 - len(sequence),
                axis=0
            )
            sequence = np.vstack([sequence, pad])

        sequence = sequence[:30]

        print("Peak Swing:", peak_idx)
        print("Sequence Shape:", sequence.shape)

        shot_name, confidence = predict_shot(sequence)
        print("Shot:", shot_name)
        print("Confidence:", confidence)

    # ---------------------------
    # Save Shot Clip
    # ---------------------------

    os.makedirs("clips", exist_ok=True)
    clip_path = save_clip(
        video_path,
        peak_idx - 20,
        peak_idx + 20,
        f"clips/{shot_name}.mp4"
    )

    # ---------------------------
    # Head Stability
    # ---------------------------

    if len(head_movements) > 0:
        avg_head_move = np.mean(head_movements)
    else:
        avg_head_move = 0

    head_stability = max(0, 100 - avg_head_move)

    # ---------------------------
    # Bat Speed
    # ---------------------------

    if len(swing_speeds) > 0:
        bat_speed = np.mean(swing_speeds)
    else:
        bat_speed = 0

    # ---------------------------
    # Stride Length
    # ---------------------------

    if len(stride_lengths) > 0:
        stride_length = max(stride_lengths)
    else:
        stride_length = 0

    # ---------------------------
    # Footwork Score
    # ---------------------------

    footwork_score = min(100, stride_length * 2)

    # ---------------------------
    # Final Frame Analysis
    # ---------------------------

    results = pose_model.predict(
        last_valid_frame,
        conf=0.25,
        verbose=False
    )[0]

    if results.keypoints is None or len(results.keypoints.xy) == 0:
        return {"error": "No player detected"}

    person = results.keypoints.xy.cpu().numpy()[0]

    print("Person Shape:", person.shape)
    print("Flatten Shape:", person.flatten().shape)

    elbow_angle = calculate_angle(
        person[6],
        person[8],
        person[10]
    )

    knee_angle = calculate_angle(
        person[12],
        person[14],
        person[16]
    )

    shoulder_angle = calculate_angle(
        person[5],
        person[6],
        person[8]
    )

    # ---------------------------
    # Technique Score
    # ---------------------------

    score = 100

    if elbow_angle < 100:
        score -= 10

    if knee_angle > 170:
        score -= 10

    if head_stability < 80:
        score -= 10

    if bat_speed < 10:
        score -= 10

    score = max(score, 0)

    # ---------------------------
    # Save Frame
    # ---------------------------

    os.makedirs("outputs", exist_ok=True)
    best_frame_path = "outputs/best_frame.jpg"
    cv2.imwrite(best_frame_path, last_valid_frame)

    # ---------------------------
    # AI Batting Score
    # ---------------------------

    batting_score = int(
        head_stability * 0.3
        + footwork_score * 0.3
        + score * 0.4
    )

    # ---------------------------
    # AI Coach Report
    # ---------------------------

    strengths = []
    weaknesses = []
    drills = []

    if head_stability > 80:
        strengths.append("Excellent head stability")
    else:
        weaknesses.append("Head movement during shot")
        drills.append("Shadow batting with still head")

    if footwork_score > 80:
        strengths.append("Good footwork")
    else:
        weaknesses.append("Limited foot movement")
        drills.append("Front foot stride drill")

    if bat_speed > 50:
        strengths.append("Good bat swing speed")
    else:
        weaknesses.append("Slow bat acceleration")
        drills.append("Reaction ball drill")

    # ---------------------------
    # Native Python Type Casting
    # ---------------------------

    head_stability = float(head_stability)
    bat_speed = float(bat_speed)
    stride_length = float(stride_length)
    footwork_score = int(footwork_score)
    batting_score = int(batting_score)
    confidence = float(confidence)

    # ---------------------------
    # Save Session Data
    # ---------------------------

    save_session(
    video_name=os.path.basename(video_path),

    batting_score=batting_score,
    head_stability=head_stability,
    bat_speed=bat_speed,
    footwork_score=footwork_score,
    stride_length=stride_length,

    shot_name=shot_name,
    confidence=confidence,

    timing_score=0,
    sweet_spot=0,
    injury_risk=0
)

    

    # ---------------------------
    # Return Result
    # ---------------------------

    return {
        "batting_score": batting_score,
        "shot": str(shot_name),
        "confidence": confidence,
        "head_stability": head_stability,
        "bat_speed": bat_speed,
        "footwork_score": footwork_score,
        "stride_length": stride_length,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "drills": drills,
        "best_frame": best_frame_path,
        "clip_path": clip_path
    }

