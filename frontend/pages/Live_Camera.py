from collections import Counter, deque
from pathlib import Path
from threading import Thread, Event, Lock
import os
import time
import shutil
import subprocess
from datetime import datetime
from uuid import uuid4
import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

# Backend Imports
from backend.ball_analysis import classify_length
from backend.ball_line import classify_line
from backend.ball_tracker import BallTracker
from backend.bat_speed import calculate_bat_speed
from backend.impact_point import impact_point
from backend.injury_detector import detect_injury_risk
from backend.shot_quality import calculate_shot_quality
from backend.sweet_spot import sweet_spot_score
from backend.timing_analysis import timing_score

# Configure Streamlit before creating any UI elements
st.set_page_config(
    page_title="Cricket AI Coach & Shot Classifier", layout="wide"
)

# Create output folders
os.makedirs("best_shots", exist_ok=True)
os.makedirs("clips", exist_ok=True)
os.makedirs("data", exist_ok=True)

st.title("🏏 Live Cricket Shot & Technique Analyzer")


# Load the existing trained checkpoints. No training is performed here.
ROOT = Path("/Users/m5/Desktop/Sports Ai/train-sports-model")
COACH_ROOT = ROOT / "ai-cricket-coach"
BAT_PATH = COACH_ROOT / "dataset_train_for_bat/runs/detect/runs/cricket_bat/yolo11n_bat_detection/weights/best.pt"
BALL_PATH = COACH_ROOT / "dataset_train_for_ball/yolo11n_ball_detection/weights/best.pt"
PLAYER_PATH = COACH_ROOT / "dataset_train_for_player/yolo11n_player_detection/weights/best.pt"
SHOT_PATH = COACH_ROOT / "shot_classification_training/best_cricket_shot_model.pth"
POSE_PATH = ROOT / "yolov8n-pose.pt"
# Optional checkpoint, not loaded in the live loop to limit inference cost.
SEGMENTATION_PATH = COACH_ROOT / "dataset_train_for_segmentation/yolo11n_batter_bat_segmentation/weights/best.pt"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CLASS_NAMES = [
    "Cover Drive", "Defensive", "Down The Wicket", "Flick", "Hook",
    "Late Cut", "Lofted Legside", "Lofted Offside", "Pull", "Reverse Sweep",
    "Scoop", "Square Cut", "Straight Drive", "Sweep", "Upper Cut",
]
CONFIDENCE_THRESHOLD = 70.0
BAT_CONF = 0.35
# Experimental, body-relative wrist-motion thresholds; tune on live footage.
SWING_MIN_TRAVEL = 0.10
SWING_MIN_RATE = 0.65
OWNER_MEMORY = 0.8
SWING_COOLDOWN = 1.5
SHOT_DISPLAY_SECONDS = 5.0
WINDOW_SECONDS = 0.8
CLIP_BEFORE = 0.8
CLIP_AFTER = 0.8
CLIP_FPS = 25
IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class CricketShotModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.feature_extractor = models.efficientnet_v2_s(weights=None).features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gru = nn.GRU(1280, 256, num_layers=1, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = self.feature_extractor(x.reshape(b * t, c, h, w))
        x = torch.flatten(self.pool(x), 1).reshape(b, t, -1)
        x, _ = self.gru(x)
        return self.classifier(x[:, -1, :])


@st.cache_resource
def load_trained_models():
    for path in (BAT_PATH, BALL_PATH, PLAYER_PATH, SHOT_PATH, POSE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
    # Pose checkpoint is still needed by the existing joint-angle dashboard.
    pose = YOLO(str(POSE_PATH))
    bat = YOLO(str(BAT_PATH))
    ball = YOLO(str(BALL_PATH))
    players = YOLO(str(PLAYER_PATH))
    # Validate the actual detector labels rather than relying on folder names.
    for detector, expected in (
        (bat, {"cricket bat"}),
        (ball, {"ball"}),
        (players, {"striker", "bowler", "fielder", "umpire", "keeper", "non-striker", "batsman", "other"}),
    ):
        actual = {str(name).strip().lower() for name in detector.names.values()}
        if actual != expected:
            raise ValueError(f"Unexpected detection classes: {actual}; expected {expected}")
    shot = CricketShotModel(len(CLASS_NAMES))
    state = torch.load(SHOT_PATH, map_location="cpu", weights_only=True)
    if "class_names" in state and list(state["class_names"]) != CLASS_NAMES:
        raise ValueError("Checkpoint class order does not match CLASS_NAMES")
    if "class_names" not in state:
        print("Shot checkpoint has no class_names metadata; using the existing class order.", flush=True)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    shot.load_state_dict(state, strict=True)
    shot.to(DEVICE).eval()
    return pose, bat, ball, players, shot


try:
    pose_model, bat_model, ball_model, player_model, shot_model = load_trained_models()
except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()

st.caption(f"Trained bat, ball, player and 15-class shot models loaded | Device: {DEVICE}")
st.caption("Speed, impact, technique and injury indicators are experimental image-based estimates, not calibrated measurements or medical assessments.")
with st.expander("Loaded detection classes"):
    st.write({"bat": bat_model.names, "ball": ball_model.names, "players": player_model.names})
    st.write({"bat": str(BAT_PATH), "ball": str(BALL_PATH), "players": str(PLAYER_PATH), "shot": str(SHOT_PATH), "pose": str(POSE_PATH)})


@torch.inference_mode()
def predict_deep_shot(frames):
    tensors = []
    for frame in frames:
        rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
        tensors.append(IMAGE_TRANSFORM(Image.fromarray(rgb)))
    x = torch.stack(tensors).unsqueeze(0).to(DEVICE)
    scores = torch.softmax(shot_model(x), dim=1)[0]
    values, indices = scores.topk(3)
    top = [(CLASS_NAMES[i], float(v) * 100) for v, i in
           zip(values.cpu().tolist(), indices.cpu().tolist())]
    print("Shot top 3:", [(name, round(score, 2)) for name, score in top], flush=True)
    return top[0]


class BufferedCamera:
    """Capture independently of inference and tolerate temporary frame failures."""
    def __init__(self, index=0):
        import sys
        self.cap = None
        self.frames = deque(maxlen=180)
        self.lock = Lock()
        self.stop = Event()
        self.failed = False
        self.error = ""
        self.thread = None
        backends = ([cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
                    if sys.platform == "darwin" else [cv2.CAP_ANY])
        for backend in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(index, backend)
                if not cap.isOpened():
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                # macOS cameras may return empty frames during startup.
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline:
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size:
                        self.frames.append((time.monotonic(), frame))
                        self.cap = cap
                        break
                    time.sleep(0.05)
                if self.cap is not None:
                    break
            except Exception as exc:
                self.error = str(exc)
            finally:
                if cap is not None and cap is not self.cap:
                    cap.release()
        if self.cap is None:
            self.failed = True
            self.error = (f"Camera {index} could not return a frame. "
                          "Check macOS camera permissions and close other camera apps."
                          + (f" Details: {self.error}" if self.error else ""))
            return
        self.error = ""
        self.thread = Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self):
        last_good_frame = time.monotonic()
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok or frame is None or not frame.size:
                    if time.monotonic() - last_good_frame >= 4.0:
                        self.error = "Camera returned no valid frames for 4 seconds."
                        self.failed = True
                        break
                    self.stop.wait(0.05)
                    continue
                last_good_frame = time.monotonic()
                with self.lock:
                    self.frames.append((last_good_frame, frame))
        except Exception as exc:
            self.error = f"Camera capture error: {exc}"
            self.failed = True
        finally:
            self.cap.release()

    def snapshot(self):
        with self.lock:
            return list(self.frames)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        elif self.cap is not None:
            self.cap.release()


def sample_shot_window(buffer, center):
    start, end = center - WINDOW_SECONDS / 2, center + WINDOW_SECONDS / 2
    samples = [(t, f) for t, f in buffer if start <= t <= end]
    if len(samples) < 16:
        return None
    times = np.array([t for t, _ in samples])
    if times[0] - start > 0.12 or end - times[-1] > 0.12 or np.max(np.diff(times)) > 0.15:
        return None
    # 16 distinct evenly spaced samples, as in training.
    indices = np.linspace(0, len(samples) - 1, 16, dtype=int)
    return [samples[i][1] for i in indices]


def save_shot_clip(buffer, center, destination):
    """Save one real-time clip from timestamped camera frames (not inference frames)."""
    samples = [(t, f) for t, f in buffer if center - CLIP_BEFORE <= t <= center + CLIP_AFTER]
    if len(samples) < 8 or samples[-1][0] - samples[0][0] < 0.5:
        raise ValueError("Not enough camera frames to save a usable clip")
    times = np.array([t for t, _ in samples])
    h, w = samples[0][1].shape[:2]
    # yuv420p needs even dimensions; preserve the real elapsed recording time.
    w, h = w - w % 2, h - h % 2
    duration = float(times[-1] - times[0])
    targets = times[0] + np.arange(max(1, round(duration * CLIP_FPS))) / CLIP_FPS
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(np.abs(times[left] - targets) <= np.abs(times[right] - targets), left, right)
    frames = [np.ascontiguousarray(cv2.resize(samples[i][1], (w, h))) for i in indices]
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.stem + '.tmp.mp4')
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        # Homebrew may not be on PATH when Streamlit is launched from an IDE.
        ffmpeg = next((str(p) for p in (Path('/opt/homebrew/bin/ffmpeg'), Path('/usr/local/bin/ffmpeg')) if p.is_file()), None)
    browser_ready = False
    try:
        if ffmpeg:
            try:
                subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
                                '-r', str(CLIP_FPS), '-i', 'pipe:0', '-an',
                                '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '23',
                                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temp)],
                               input=b''.join(f.tobytes() for f in frames),
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True, timeout=25)
                browser_ready = True
            except (OSError, subprocess.SubprocessError) as exc:
                print(f'H.264 encoding failed; using OpenCV MP4: {exc}', flush=True)
                temp.unlink(missing_ok=True)
        if not browser_ready:
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), CLIP_FPS, (w, h))
            try:
                if not writer.isOpened():
                    raise RuntimeError('Could not open video writer')
                for f in frames:
                    writer.write(f)
            finally:
                writer.release()
        if not temp.is_file() or temp.stat().st_size == 0:
            raise RuntimeError('Video encoder did not produce a clip')
        temp.replace(destination)
        return round(len(frames) / CLIP_FPS, 2), browser_ready
    finally:
        temp.unlink(missing_ok=True)


def record_shot_event(runtime, center, buffer, label, confidence, status):
    """Exactly one row and at most one clip per finalized swing trigger."""
    runtime['shot_counter'] += 1
    number = runtime['shot_counter']
    event_time = time.time() - (time.monotonic() - center)
    wall = datetime.fromtimestamp(event_time).astimezone()
    session_id = runtime['shot_session_id']
    stem = ''.join(c if c.isalnum() else '_' for c in (label or 'unclassified').lower())
    destination = COACH_ROOT / 'clips' / session_id / f'{number:04d}_{wall:%H%M%S_%f}_{stem}.mp4'
    row = dict(shot_number=number, shot=label or 'Unclassified', status=status,
               confidence=round(confidence, 2) if confidence is not None else None,
               timestamp=wall.isoformat(timespec='milliseconds'),
               time=wall.strftime('%H:%M:%S.%f')[:-3],
               elapsed_seconds=round(max(0., center - runtime['shot_session_start']), 2),
               clip='', duration_seconds=None, browser_ready=False, save_error='')
    try:
        duration, ready = save_shot_clip(buffer, center, destination)
        row.update(clip=str(destination.relative_to(COACH_ROOT)), duration_seconds=duration, browser_ready=ready)
    except Exception as exc:
        row['save_error'] = str(exc)
        print(f'Shot {number} clip failed: {exc}', flush=True)
    runtime['shot_events'].append(row)
    # Rewrite one small per-session CSV atomically; no per-frame duplicate rows.
    csv_path = COACH_ROOT / 'data' / 'shot_sessions' / f'{session_id}.csv'
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = csv_path.with_suffix('.tmp')
        pd.DataFrame(runtime['shot_events']).to_csv(tmp, index=False)
        tmp.replace(csv_path)
    except Exception as exc:
        row['save_error'] += f' | CSV save failed: {exc}'
        print(row['save_error'], flush=True)
    print(f"Shot {number}: {row['time']} | {row['shot']} | {status} | {row['clip']}", flush=True)
    return row


def box_iou(a, b):
    overlap = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0)
    inter = float(np.prod(overlap))
    return inter / max(float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2])) - inter, 1.0)


class LiveSwingGate:
    """Associate a real bat with visible wrists; trigger once per motion burst.
    Short association memory is NOT a fresh bat detection or a speed sample.
    """
    def __init__(self):
        self.owner = None
        self.last_seen = -float("inf")
        self.history = deque()
        self.armed = True
        self.quiet_since = None
        self.last_trigger = -float("inf")

    def update(self, now, people, bats):
        recent = self.owner is not None and now - self.last_seen <= OWNER_MEMORY
        same = None
        if recent and people:
            idx = max(range(len(people)), key=lambda i: box_iou(people[i][0], self.owner))
            if box_iou(people[idx][0], self.owner) >= 0.25:
                same = idx
        best = None
        cost = float("inf")
        for i, (p, wrists) in enumerate(people):
            if recent and same is not None and i != same:
                continue
            height = max(float(p[3] - p[1]), 1.0)
            limit = 0.30 if same == i else 0.22
            for b, conf, label in bats:
                for w in wrists.values():
                    distance = float(np.linalg.norm(w - np.clip(w, b[:2], b[2:]))) / height
                    candidate_cost = distance + 0.10 * (1.0 - conf)
                    if distance <= limit and candidate_cost < cost:
                        cost = candidate_cost
                        best = (i, b, conf, label)
        if best is not None:
            i = best[0]
            if not recent or same != i:
                self.history.clear()
                self.quiet_since = None
                self.armed = True
            self.last_seen = now
            status = "BATSMAN - READY"
        elif recent and same is not None:
            i = same
            status = "BATSMAN - LAST SEEN"
        else:
            self.owner = None
            self.history.clear()
            self.quiet_since = None
            self.armed = True
            return None, None, "No confirmed batsman", False, None
        p, wrists = people[i]
        self.owner = p.copy()
        height = max(float(p[3] - p[1]), 1.0)
        center = (p[:2] + p[2:]) / 2
        relative = {k: (w - center) / height for k, w in wrists.items()}
        while self.history and now - self.history[0][0] > 0.65:
            self.history.popleft()
        moving = False
        trigger_center = None
        for t, previous in self.history:
            dt = now - t
            if dt < 0.08:
                continue
            distances = [float(np.linalg.norm(w - previous[k])) for k, w in relative.items() if k in previous]
            if distances and max(distances) >= SWING_MIN_TRAVEL and max(distances) / dt >= SWING_MIN_RATE:
                moving = True
                trigger_center = (now + t) / 2
                break
        if relative:
            self.history.append((now, relative))
        started = None
        if moving:
            self.quiet_since = None
            if self.armed and now - self.last_trigger >= SWING_COOLDOWN:
                started = trigger_center
                self.last_trigger = now
                self.armed = False
        elif relative:
            if self.quiet_since is None:
                self.quiet_since = now
            if now - self.quiet_since >= 0.25:
                self.armed = True
        return i, best, status, moving, started


def live_observations(pose_results, bat_results, bat_model):
    people, bats = [], []
    keypoints = pose_results.keypoints
    if keypoints is not None and pose_results.boxes is not None:
        xy = keypoints.xy.cpu().numpy()
        conf = keypoints.conf.cpu().numpy() if keypoints.conf is not None else None
        for i, p in enumerate(pose_results.boxes.xyxy.cpu().numpy()):
            if i >= len(xy):
                break
            wrists = {k: xy[i, k] for k in (9, 10)
                      if (conf is None or conf[i, k] >= 0.35)
                      and np.isfinite(xy[i, k]).all() and np.all(xy[i, k] > 0)}
            people.append((p, wrists))
    for box in bat_results.boxes:
        label = str(bat_model.names[int(box.cls[0])])
        score = float(box.conf[0])
        if label.strip().lower() in {"bat", "cricket bat"} and score >= BAT_CONF:
            bats.append((box.xyxy[0].cpu().numpy(), score, label))
    return people, bats


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
        a[1] - b[1], a[0] - b[0]
    )
    angle = np.abs(radians * 180 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


# -----------------------------------------------------------------------------
# Runtime State & Reset Configuration
# -----------------------------------------------------------------------------
def reset_session():
    return {
        "session_active": False,
        "paused": False,
        "session_data": [],
        "shot_history": [],
        "shot_events": [],
        "shot_session_id": datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8],
        "shot_session_start": time.monotonic(),
        "score_history": [],
        "best_score": 0.0,
        "best_shot": "",
        "best_confidence": 0.0,
        "best_frame": None,
        "wrist_points": [],
        "clip_counter": 0,
        "shot_recording": False,
        "shot_frames": [],
        "shot_counter": 0,
        "shot_cooldown": 0,
        "shot_idle_frames": 0,
        "shot_min_frames": 8,
        "shot_max_frames": 120,
    }


# A full Streamlit rerun closes the previous camera generator first.
old_loop = st.session_state.pop("_live_camera_loop", None)
if old_loop is not None:
    old_loop.close()
    st.session_state["shot_recording"] = False
    st.session_state["shot_frames"] = []
    st.session_state["shot_idle_frames"] = 0

live_runtime = reset_session()

# Sync with st.session_state for persistence across reruns
for key, val in live_runtime.items():
    if key not in st.session_state:
        st.session_state[key] = val

# -----------------------------------------------------------------------------
# Sidebar Controls
# -----------------------------------------------------------------------------
st.sidebar.header("🕹️ Session Controls")
col_c1, col_c2 = st.sidebar.columns(2)

if col_c1.button("Start Session"):
    if not st.session_state.session_active:
        for key, value in reset_session().items():
            st.session_state[key] = value
    st.session_state.pop("_live_camera_error", None)
    st.session_state.session_active = True
    st.session_state.paused = False

if col_c2.button("Pause Analysis"):
    if st.session_state.session_active:
        st.session_state.paused = True

if col_c1.button("Resume Analysis"):
    if st.session_state.session_active:
        st.session_state.paused = False

if col_c2.button("End Session"):
    if (
        st.session_state.session_active
        and st.session_state.session_data
    ):
        df_session = pd.DataFrame(st.session_state.session_data)
        csv_file = "data/sessions.csv"
        if os.path.exists(csv_file):
            df_session.to_csv(
                csv_file, mode="a", header=False, index=False
            )
        else:
            df_session.to_csv(csv_file, index=False)
        st.sidebar.success("Session saved to CSV!")
    st.session_state.session_active = False
    st.session_state.paused = False

if st.sidebar.button("Save Report"):
    if st.session_state.session_data:
        df_session = pd.DataFrame(st.session_state.session_data)
        df_session.to_csv("data/sessions_report.csv", index=False)
        st.sidebar.success("Report exported successfully!")

# UI Placeholders
frame_placeholder = st.empty()
swing_alert_placeholder = st.empty()

st.markdown("### 📊 Primary Performance Indicators")
metrics_placeholder = st.empty()

shot_quality_placeholder = st.empty()
impact_image_placeholder = st.empty()

st.markdown("### 📐 Advanced Biomechanical Metrics")
adv_metrics_placeholder = st.empty()

st.markdown("---")
st.markdown("### 📈 Live Session Analytics")

analytics_col1, analytics_col2 = st.columns(2)

with analytics_col1:
    st.subheader("Performance Trend")
    trend_chart_placeholder = st.empty()

with analytics_col2:
    st.subheader("Shot Distribution")
    @st.fragment(run_every=1.0)
    def render_distribution():
        events = st.session_state.get("shot_events", [])
        confirmed = [r["shot"] for r in events if r["status"] == "Confirmed"]
        if confirmed:
            counts = pd.Series(confirmed).value_counts().rename_axis("Shot").reset_index(name="Count")
            st.bar_chart(counts, x="Shot", y="Count")
        else:
            st.caption("No confirmed shots yet.")
    render_distribution()

st.subheader("Shot Timeline & Video Replay")

@st.fragment(run_every=1.0)
def render_shot_timeline():
    events = st.session_state.get("shot_events", [])
    if not events:
        st.caption("Perform a batting swing to record your first shot.")
        return
    df = pd.DataFrame(events)
    a, b, c = st.columns(3)
    a.metric("Recorded events", len(df))
    b.metric("Confirmed shots", int((df.status == "Confirmed").sum()))
    c.metric("Saved videos", int(df["clip"].fillna("").ne("").sum()))
    chart = alt.Chart(df).mark_circle(size=100).encode(
        x=alt.X("elapsed_seconds:Q", title="Session time (seconds)"),
        y=alt.Y("shot:N", title="Predicted shot"),
        color=alt.Color("status:N", title="Classification status"),
        tooltip=["shot_number:Q", "time:N", "shot:N", "confidence:Q", "status:N"]
    ).interactive()
    st.altair_chart(chart, width="stretch")
    st.dataframe(df[["shot_number", "time", "elapsed_seconds", "shot", "confidence", "status", "duration_seconds", "clip", "save_error"]],
                 hide_index=True, width="stretch")
    saved = [r for r in events if r["clip"]]
    if saved:
        labels = {r["shot_number"]: f"#{r['shot_number']} | {r['time']} | {r['shot']} ({r['status']})" for r in saved}
        choices = list(labels)
        choice = st.selectbox("Replay a saved shot", choices, format_func=labels.get,
                              key="shot_replay_" + st.session_state.shot_session_id)
        event = next(r for r in saved if r["shot_number"] == choice)
        path = COACH_ROOT / event["clip"]
        if path.is_file():
            if event["browser_ready"]:
                st.video(str(path))
            else:
                st.caption("MP4 saved. Open in QuickTime/VLC; install FFmpeg for browser playback.")
            st.caption(f"Saved locally: {path}")
        else:
            st.warning("Video file is missing from disk.")
    st.caption(f"CSV: data/shot_sessions/{st.session_state.shot_session_id}.csv")

render_shot_timeline()

st.markdown("---")
st.subheader("💡 AI Coach Feedback")
fatigue_alert_placeholder = st.empty()
feedback_placeholder = st.empty()

injury_analysis_placeholder = st.empty()
best_shot_placeholder = st.empty()


# -----------------------------------------------------------------------------
# Streamlit Fragment for Camera Loop
# -----------------------------------------------------------------------------
def camera_loop():
    # Bind st.session_state values to runtime dict for execution
    runtime = {
        key: st.session_state[key] for key in reset_session().keys()
    }
    runtime["session_active"] = st.session_state.session_active
    runtime["paused"] = st.session_state.paused
    runtime["session_data"] = st.session_state.session_data
    runtime["shot_history"] = st.session_state.shot_history
    runtime["score_history"] = st.session_state.score_history
    runtime["best_score"] = st.session_state.best_score
    runtime["best_shot"] = st.session_state.best_shot
    runtime["best_confidence"] = st.session_state.best_confidence
    runtime["best_frame"] = st.session_state.best_frame
    runtime["wrist_points"] = st.session_state.wrist_points
    runtime["clip_counter"] = st.session_state.clip_counter
    runtime["shot_recording"] = st.session_state.shot_recording
    runtime["shot_frames"] = st.session_state.shot_frames
    runtime["shot_counter"] = st.session_state.shot_counter
    runtime["shot_cooldown"] = st.session_state.shot_cooldown
    runtime["shot_idle_frames"] = st.session_state.shot_idle_frames
    runtime["shot_min_frames"] = st.session_state.shot_min_frames
    runtime["shot_max_frames"] = st.session_state.shot_max_frames

    if not runtime["session_active"]:
        st.info(
            "Click **Start Session** in the sidebar to begin the live analysis."
        )
        return

    camera = BufferedCamera()
    if camera.thread is None:
        camera.close()
        st.session_state["_live_camera_error"] = camera.error
        st.error(camera.error)
        st.session_state.session_active = False
        return

    try:
        ball_tracker = BallTracker()
    except Exception:
        camera.close()
        raise
    bat_path = []
    prev_bat_x, prev_bat_y = None, None
    prev_ball_x, prev_ball_y = None, None
    ball_speed, ball_length, ball_line = 0.0, "N/A", "N/A"
    timing_label, timing_val, sweet_spot, impact = "N/A", 0.0, 0.0, "N/A"
    impact_detected, impact_frame = False, None
    head_positions = []
    prev_foot_position = None
    bat_speed_history = []
    device = DEVICE
    last_frame_time = -1.0
    pending_swing = None
    swing_gate = LiveSwingGate()
    previous_owner = None
    shot, confidence = "Waiting for swing", 0.0
    last_prediction_time = -float("inf")
    swing_peak_score = 0.0
    swing_peak_frame = None

    try:
        while st.session_state.session_active and not camera.failed:
            buffer = camera.snapshot()
            if not buffer or buffer[-1][0] == last_frame_time:
                yield
                continue
            captured_at, frame = buffer[-1]
            last_frame_time = captured_at

            # YOLO Inference via MPS and 416 resolution
            pose_results = pose_model.predict(
                frame, device=device, imgsz=640, conf=0.40, verbose=False
            )[0]
            bat_results = bat_model.predict(
                frame, device=device, imgsz=960, conf=BAT_CONF, verbose=False
            )[0]
            ball_results = ball_model.predict(
                frame, device=device, imgsz=416, verbose=False
            )[0]

            player_results = player_model.predict(
                frame, device=device, imgsz=416, conf=0.35, verbose=False
            )[0]
            annotated = pose_results.plot()
            player_count = len(pose_results.boxes)
            for box in player_results.boxes:
                label = player_model.names[int(box.cls[0])]
                score = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
                cv2.putText(annotated, f"Role: {label} {score:.2f}",
                            (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 180, 0), 2)

            people, bats = live_observations(pose_results, bat_results, bat_model)
            owner_idx, association, batsman_status, swing_detected, swing_center = swing_gate.update(
                captured_at, people, bats
            )
            if owner_idx is not None:
                owner_box = people[owner_idx][0]
                x1, y1, x2, y2 = map(int, owner_box)
                owner_color = (0, 255, 0) if association is not None else (0, 200, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), owner_color, 2)
                cv2.putText(annotated, batsman_status, (x1, max(84, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, owner_color, 2)
                if previous_owner is not None and box_iou(previous_owner, owner_box) < 0.25:
                    prev_bat_x, prev_bat_y = None, None
                    bat_path.clear()
                previous_owner = owner_box.copy()
            else:
                previous_owner = None
            for b, score, label in bats:
                if association is not None and np.array_equal(b, association[1]):
                    continue
                bx1, by1, bx2, by2 = map(int, b)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 200, 255), 1)
                cv2.putText(annotated, f"Unassigned bat {score:.2f}", (bx1, max(85, by1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            selected_box = None
            selected_label = "Bat"
            selected_confidence = 0.0
            if association is not None:
                _, b, selected_confidence, selected_label = association
                selected_box = tuple(map(int, b))

            if selected_box is not None and selected_confidence >= BAT_CONF:
                x1, y1, x2, y2 = selected_box
                cv2.rectangle(
                    annotated, (x1, y1), (x2, y2), (0, 255, 0), 3
                )
                cv2.putText(
                    annotated,
                    f"{selected_label} {selected_confidence:.2f}",
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                bat_detected = True
                bat_center_x = (x1 + x2) // 2
                bat_center_y = (y1 + y2) // 2
                bat_path.append((bat_center_x, bat_center_y))
                if len(bat_path) > 30:
                    bat_path.pop(0)
            else:
                bat_detected = False
                bat_center_x = None
                bat_center_y = None
                bat_path.clear()

            if (
                bat_detected
                and prev_bat_x is not None
                and prev_bat_y is not None
            ):
                raw_bat_speed = calculate_bat_speed(
                    prev_bat_x, prev_bat_y, bat_center_x, bat_center_y
                )
            else:
                raw_bat_speed = 0.0

            if bat_detected:
                prev_bat_x, prev_bat_y = bat_center_x, bat_center_y
            else:
                prev_bat_x, prev_bat_y = None, None

            ball_detected = False
            for box in ball_results.boxes:
                cls = int(box.cls[0])
                label = ball_model.names[cls]
                if (
                    label.lower() == "cricket ball"
                    or label.lower() == "ball"
                ):
                    ball_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    ball_x = int((x1 + x2) / 2)
                    ball_y = int((y1 + y2) / 2)
                    ball_speed = ball_tracker.update(ball_x, ball_y)
                    ball_length = classify_length(ball_y)
                    ball_line = classify_line(ball_x, frame.shape[1])

                    if bat_center_x is not None:
                        sweet_spot = sweet_spot_score(bat_center_x, ball_x)
                        timing_label, timing_val = timing_score(
                            bat_center_x, ball_x
                        )
                        impact = impact_point(bat_center_x, ball_x)

                    cv2.circle(
                        annotated,
                        (ball_x, ball_y),
                        10,
                        (255, 0, 0),
                        -1,
                    )
                    prev_ball_x, prev_ball_y = ball_x, ball_y
                    break

            if not ball_detected:
                prev_ball_x, prev_ball_y = None, None
                ball_length, ball_line = "N/A", "N/A"
                timing_label, sweet_spot, impact = "N/A", 0.0, "N/A"

            for i in range(1, len(ball_tracker.ball_path)):
                cv2.line(
                    annotated,
                    ball_tracker.ball_path[i - 1],
                    ball_tracker.ball_path[i],
                    (0, 255, 255),
                    2,
                )

            # One event owns both the prediction and its video. Wait for follow-through.
            if swing_center is not None and pending_swing is None:
                pending_swing = swing_center
                swing_peak_score = 0.0
                swing_peak_frame = None
                shot, confidence = "Analysing swing...", 0.0
                print("Automatic swing trigger", flush=True)

            new_prediction = False
            if pending_swing is not None and captured_at >= pending_swing + CLIP_AFTER:
                event_center = pending_swing
                event_buffer = camera.snapshot()
                samples = sample_shot_window(event_buffer, event_center)
                label = None
                event_confidence = None
                status = 'Insufficient frames'
                if samples is not None:
                    label, confidence = predict_deep_shot(samples)
                    event_confidence = confidence
                    status = 'Confirmed' if confidence >= CONFIDENCE_THRESHOLD else 'Uncertain'
                    shot = label if status == 'Confirmed' else f"Uncertain: {label}"
                    new_prediction = True
                else:
                    shot, confidence = "Insufficient camera frames", 0.0
                row = record_shot_event(runtime, event_center, event_buffer, label, event_confidence, status)
                if status == 'Confirmed':
                    runtime["shot_history"].append(dict(row))
                    runtime["best_confidence"] = max(runtime["best_confidence"], confidence)
                st.session_state["shot_events"] = runtime["shot_events"]
                st.session_state["shot_counter"] = runtime["shot_counter"]
                last_prediction_time = time.monotonic()
                pending_swing = None

            if pending_swing is None and captured_at - last_prediction_time > SHOT_DISPLAY_SECONDS:
                shot, confidence = "Waiting for swing", 0.0

            color = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 255, 255)
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 62), (15, 15, 15), -1)
            cv2.putText(annotated, f"Shot: {shot}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(annotated, f"Confidence: {confidence:.1f}% | People: {player_count} | Bats: {len(bats)}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

            keypoints = pose_results.keypoints
            if swing_detected:
                swing_alert_placeholder.success("🏏 Swing Detected!")
            else:
                swing_alert_placeholder.empty()
            if keypoints is None or len(keypoints.xy) == 0:
                frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
                with adv_metrics_placeholder.container():
                    a, b, c, d = st.columns(4)
                    a.metric("Current Shot", shot)
                    b.metric("Confidence", f"{confidence:.1f}%")
                    c.metric("Players", player_count)
                    d.metric("Pose", "Not detected")
                with metrics_placeholder.container():
                    a, b, c = st.columns(3)
                    a.metric("Bat Associated", "YES" if bat_detected else "NO")
                    b.metric("Ball Detected", "YES" if ball_detected else "NO")
                    c.metric("Swing Detected", "YES" if swing_detected else "NO")
                for key, val in runtime.items():
                    st.session_state[key] = val
                yield
                continue
            # Match pose to detected batsman where possible; otherwise use bat proximity.
            poses = keypoints.xy.cpu().numpy()
            batsmen = [b.xyxy[0].cpu().numpy() for b in player_results.boxes
                       if player_model.names[int(b.cls[0])].lower() in {"batsman", "batsmen", "striker"}]
            target = None
            if batsmen:
                if bat_detected:
                    target_box = min(batsmen, key=lambda b: np.linalg.norm((b[:2] + b[2:]) / 2 - [bat_center_x, bat_center_y]))
                else:
                    target_box = max(batsmen, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
                target = (target_box[:2] + target_box[2:]) / 2
            elif bat_detected:
                target = np.array([bat_center_x, bat_center_y])
            kp = poses[owner_idx] if owner_idx is not None else (poses[0] if target is None else min(poses, key=lambda p: np.linalg.norm(np.mean(p[[5, 6, 11, 12]], axis=0) - target)))

            if raw_bat_speed > 30:
                impact_detected = True
                impact_frame = frame.copy()

            bat_speed_history.append(raw_bat_speed)
            if len(bat_speed_history) > 10:
                bat_speed_history.pop(0)
            bat_speed = float(np.mean(bat_speed_history))

            for i in range(1, len(bat_path)):
                cv2.line(
                    annotated,
                    bat_path[i - 1],
                    bat_path[i],
                    (0, 255, 255),
                    3,
                )

            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(
                annotated_rgb, channels="RGB", width="stretch"
            )

            nose = kp[0]
            left_shoulder, right_shoulder = kp[5], kp[6]
            left_elbow, right_elbow = kp[7], kp[8]
            left_wrist, right_wrist = kp[9], kp[10]

            runtime["wrist_points"].append(
                [left_wrist[0], left_wrist[1]]
            )

            left_hip, right_hip = kp[11], kp[12]
            left_knee, right_knee = kp[13], kp[14]
            left_ankle, right_ankle = kp[15], kp[16]

            elbow_angle = calculate_angle(kp[5], kp[7], kp[9])
            knee_angle = calculate_angle(kp[11], kp[13], kp[15])

            head_positions.append(nose[0])
            if len(head_positions) > 30:
                head_positions.pop(0)
            movement = np.std(head_positions)
            head_stability = max(0.0, 100.0 - movement)

            current_foot_position = left_ankle
            if prev_foot_position is not None:
                dx_foot = current_foot_position[0] - prev_foot_position[0]
                dy_foot = current_foot_position[1] - prev_foot_position[1]
                movement_foot = np.sqrt(dx_foot**2 + dy_foot**2)
                footwork_score = (
                    0 if movement_foot < 5 else min(100, movement_foot * 5)
                )
            else:
                footwork_score = 0
            prev_foot_position = current_foot_position

            quality = calculate_shot_quality(
                bat_speed, head_stability, footwork_score, confidence
            )
            injury_risk, reasons = detect_injury_risk(
                head_stability, footwork_score, knee_angle
            )

            batting_score = (
                0
                if not swing_detected
                else (
                    head_stability * 0.4
                    + footwork_score * 0.3
                    + bat_speed * 0.3
                )
            )

            runtime["score_history"].append(batting_score)
            avg_score = (
                float(np.mean(runtime["score_history"]))
                if runtime["score_history"]
                else 0.0
            )

            if swing_detected and (pending_swing is not None or new_prediction) and batting_score > swing_peak_score:
                swing_peak_score = batting_score
                swing_peak_frame = frame.copy()
            if new_prediction and confidence >= CONFIDENCE_THRESHOLD and swing_peak_score > runtime["best_score"] and swing_peak_frame is not None:
                runtime["best_score"] = swing_peak_score
                runtime["best_frame"] = swing_peak_frame
                runtime["best_shot"] = shot
                cv2.imwrite(
                    "best_shots/best_shot.jpg",
                    runtime["best_frame"],
                )

            runtime["session_data"].append(
                {
                    "timestamp": time.time(),
                    "shot": shot,
                    "confidence": confidence,
                    "bat_speed": bat_speed,
                    "ball_speed": ball_speed,
                    "ball_length": ball_length,
                    "ball_line": ball_line,
                    "sweet_spot": sweet_spot,
                    "timing_score": timing_label,
                    "impact_point": impact,
                    "head_stability": head_stability,
                    "footwork_score": footwork_score,
                    "batting_score": batting_score,
                    "power_score": quality["power"],
                    "balance_score": quality["balance"],
                    "overall_score": quality["overall"],
                }
            )

            # Sync runtime state back to st.session_state
            for key, val in runtime.items():
                st.session_state[key] = val

            # Dashboard UI Updates
            with metrics_placeholder.container():
                st.subheader("System Status")
                colA, colB, colC, colD, colE, colF = st.columns(6)
                colA.metric("Bat Associated", "YES" if bat_detected else "NO")
                colB.metric(
                    "Ball Detected", "YES" if ball_detected else "NO"
                )
                colC.metric(
                    "Swing Detected", "YES" if swing_detected else "NO"
                )
                colD.metric(
                    "Shot System", "ANALYSING" if pending_swing is not None else ("READY" if owner_idx is not None else "WAITING")
                )
                colE.metric("Impact (estimate)", "YES" if impact_detected else "NO")
                colF.metric("Players", player_count)

                st.markdown("---")

                col1, col2, col3, col4, col5, col6, col7, col8 = st.columns(
                    8
                )
                col1.metric("Bat Speed", round(bat_speed, 1))
                col2.metric("Ball Speed", round(ball_speed, 1))
                col3.metric("Ball Length", ball_length)
                col4.metric("Ball Line", ball_line)
                col5.metric("Timing", timing_label)
                col6.metric("Impact Point", impact)
                col7.metric("Sweet Spot %", f"{round(sweet_spot, 1)}%")
                col8.metric(
                    "Head Stability", f"{round(head_stability, 1)}%"
                )

                col9, col10, col11, col12, col13 = st.columns(5)
                col9.metric("Batting Score", round(batting_score))
                col10.metric("Footwork", round(footwork_score, 1))
                col11.metric("Injury Risk", injury_risk)
                col12.metric("Session Average", round(avg_score))
                col13.metric(
                    "Best Shot",
                    (
                        runtime["best_shot"]
                        if runtime["best_shot"] != ""
                        else "N/A"
                    ),
                    delta=(
                        f"{round(runtime['best_score'])}"
                        if runtime["best_score"] > 0
                        else None
                    ),
                )

            with shot_quality_placeholder.container():
                st.subheader("🎯 Shot Quality Analysis")
                s_col1, s_col2, s_col3, s_col4 = st.columns(4)
                s_col1.metric("Timing", timing_label)
                s_col2.metric("Power", quality["power"])
                s_col3.metric("Balance", quality["balance"])
                s_col4.metric("Overall", quality["overall"])

            with impact_image_placeholder.container():
                if impact_frame is not None:
                    st.subheader("🏏 Impact Frame")
                    st.image(
                        impact_frame,
                        channels="BGR",
                        width="stretch",
                    )

            with adv_metrics_placeholder.container():
                m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                m_col1.metric("Elbow Angle", f"{round(elbow_angle)}°")
                m_col2.metric("Knee Angle", f"{round(knee_angle)}°")
                m_col3.metric("Current Shot", shot)
                m_col4.metric(
                    "Confidence", f"{round(confidence, 1)}%"
                )

            trend_df = pd.DataFrame(
                {"Score": runtime["score_history"]}
            )
            trend_chart_placeholder.line_chart(trend_df)

            with fatigue_alert_placeholder.container():
                if len(runtime["score_history"]) > 20:
                    recent = float(
                        np.mean(runtime["score_history"][-10:])
                    )
                    older = float(
                        np.mean(runtime["score_history"][:10])
                    )
                    if recent < older - 15:
                        st.error(
                            "🚨 Fatigue detected! Score dropped significantly."
                        )

            with injury_analysis_placeholder.container():
                st.subheader("🚑 Injury Analysis")
                if reasons:
                    for reason in reasons:
                        st.warning(reason)
                else:
                    st.success("No injury risk detected")

            with best_shot_placeholder.container():
                if runtime["best_frame"] is not None:
                    st.subheader("🏆 Best Shot")
                    st.image(
                        runtime["best_frame"],
                        channels="BGR",
                        width="stretch",
                    )
                    st.success(
                        f"{runtime['best_shot']} | Score {round(runtime['best_score'])}"
                    )

            yield

        if camera.failed:
            st.session_state["_live_camera_error"] = camera.error or "Camera feed stopped."
            st.error(st.session_state["_live_camera_error"])
            st.session_state.session_active = False
    finally:
        camera.close()


# Reset on each full app run so the fragment can reserve its external UI slots.
_camera_layout_reserved = False


@st.fragment(run_every=0.1)
def run_camera_fragment():
    global _camera_layout_reserved
    if not _camera_layout_reserved:
        # Reserve every placeholder before any early return or camera-loop yield.
        # This also covers conditional charts, pose metrics and swing alerts.
        for placeholder in (
            frame_placeholder,
            swing_alert_placeholder,
            metrics_placeholder,
            shot_quality_placeholder,
            impact_image_placeholder,
            adv_metrics_placeholder,
            trend_chart_placeholder,
            fatigue_alert_placeholder,
            feedback_placeholder,
            injury_analysis_placeholder,
            best_shot_placeholder,
        ):
            placeholder.empty()
        _camera_layout_reserved = True

    if not st.session_state.session_active:
        if st.session_state.get("_live_camera_error"):
            st.error(st.session_state["_live_camera_error"])
        st.info("Click Start Session to begin live analysis.")
        return
    if st.session_state.paused:
        st.info("Analysis paused.")
        return
    if "_live_camera_loop" not in st.session_state:
        st.session_state["_live_camera_loop"] = camera_loop()
    try:
        next(st.session_state["_live_camera_loop"])
    except StopIteration:
        st.session_state.pop("_live_camera_loop", None)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        st.session_state["_live_camera_error"] = f"Live analysis failed: {exc}"
        loop = st.session_state.pop("_live_camera_loop", None)
        if loop is not None:
            loop.close()
        st.session_state.session_active = False
        st.error(f"Live analysis failed: {exc}")


# Trigger the live fragment
run_camera_fragment()

# Save Heatmap Data Button
if st.button("Save Heatmap Data"):
    if st.session_state.wrist_points:
        pd.DataFrame(
            st.session_state.wrist_points, columns=["x", "y"]
        ).to_csv("data/heatmap_points.csv", index=False)
        st.success("Heatmap data saved.")
    else:
        st.warning("No wrist points recorded yet.")

