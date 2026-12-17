"""AI Cricket Coach: uploaded-video classification with the tested local checkpoint.
Replace frontend/app.py only. Live_Camera.py and all model weights stay unchanged.
"""
import sys
import os
import math
import uuid
import shutil
import subprocess
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image
import streamlit as st
import requests
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEFAULT_WEIGHTS = ROOT / 'shot_classification_training/best_cricket_shot_model.pth'
BAT_PATH = ROOT / 'dataset_train_for_bat/runs/detect/runs/cricket_bat/yolo11n_bat_detection/weights/best.pt'
POSE_PATH = ROOT.parent / 'yolov8n-pose.pt'
CLASS_NAMES = [
    'Cover Drive', 'Defensive', 'Down The Wicket', 'Flick', 'Hook',
    'Late Cut', 'Lofted Legside', 'Lofted Offside', 'Pull', 'Reverse Sweep',
    'Scoop', 'Square Cut', 'Straight Drive', 'Sweep', 'Upper Cut',
]
WINDOW_SECONDS = 0.8
BAT_CONF = 0.35
OWNER_MEMORY = 0.8
SWING_MIN_TRAVEL = 0.10
SWING_MIN_RATE = 0.65
SWING_COOLDOWN = 1.5
CLIP_BEFORE = CLIP_AFTER = 0.8
CLIP_FPS = 30
TRANSFORM = transforms.Compose([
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


def load_model(path, device):
    if not path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if 'class_names' in state:
        if list(state['class_names']) != CLASS_NAMES:
            raise ValueError('Checkpoint class order differs from existing Live_Camera.py. Check training labels.')
    else:
        print('NOTE: No class_names metadata; using the existing Live_Camera.py class order. Verify against training labels.')
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    model = CricketShotModel(len(CLASS_NAMES))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def sample_window(buffer, center):
    start, end = center - WINDOW_SECONDS / 2, center + WINDOW_SECONDS / 2
    samples = [(t, f) for t, f in buffer if start <= t <= end]
    if len(samples) < 16:
        return None
    times = np.array([t for t, _ in samples])
    if times[0] - start > 0.12 or end - times[-1] > 0.12 or np.max(np.diff(times)) > 0.15:
        return None
    indices = np.linspace(0, len(samples) - 1, 16, dtype=int)
    return [samples[i][1] for i in indices]


@torch.inference_mode()
def predict(model, frames, device):
    tensors = [TRANSFORM(Image.fromarray(cv2.cvtColor(cv2.resize(f, (224, 224)), cv2.COLOR_BGR2RGB))) for f in frames]
    x = torch.stack(tensors).unsqueeze(0).to(device)
    scores = torch.softmax(model(x), dim=1)[0]
    values, indices = scores.topk(3)
    return [(CLASS_NAMES[i], float(v) * 100) for v, i in zip(values.cpu().tolist(), indices.cpu().tolist())]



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



@st.cache_resource
def cached_classifier(path, modified_ns, device):
    # Include mtime in cache key when a checkpoint is replaced.
    return load_model(Path(path), device)


@st.cache_resource
def cached_detectors(bat_path, bat_mtime, pose_path, pose_mtime):
    return YOLO(bat_path), YOLO(pose_path)


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open uploaded video.')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or count < 2:
            raise ValueError('Invalid video FPS or frame count.')
        return fps, count
    finally:
        cap.release()


def read_window(path, fps, count, center):
    """Decode consecutive frames around the shot, using source-video timestamps."""
    start = max(0, int(math.floor((center - CLIP_BEFORE) * fps)))
    end = min(count - 1, int(math.ceil((center + CLIP_AFTER) * fps)))
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video for sampling.')
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError('Video seeking failed. Convert the input to MP4 and retry.')
        frames = []
        for index in range(start, end + 1):
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                break
            frames.append((index / fps, frame))
        return frames
    finally:
        cap.release()


def valid_center(center, fps, count):
    return math.isfinite(center) and 0.4 <= center <= (count - 1) / fps - 0.4


def detect_swing_centers(path, fps, count, device, progress):
    """Experimental candidate finder; not a trained shot/no-shot classifier."""
    for p in (BAT_PATH, POSE_PATH):
        if not p.is_file():
            raise FileNotFoundError(f'Missing detector: {p}')
    bat, pose = cached_detectors(str(BAT_PATH), BAT_PATH.stat().st_mtime_ns,
                                 str(POSE_PATH), POSE_PATH.stat().st_mtime_ns)
    cap = cv2.VideoCapture(str(path))
    gate = LiveSwingGate()
    centers = []
    stride = max(1, round(fps / 12))
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video for automatic scan.')
        index = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if index % stride == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                b = bat.predict(frame, imgsz=960, conf=BAT_CONF, device=device, verbose=False)[0]
                p = pose.predict(frame, imgsz=640, conf=0.40, device=device, verbose=False)[0]
                people, bats = live_observations(p, b, bat)
                _, _, _, _, center = gate.update(index / fps, people, bats)
                if center is not None and valid_center(center, fps, count):
                    if not centers or center - centers[-1] >= 1.2:
                        centers.append(float(center))
                if len(centers) >= 100:
                    break
                if index % (stride * 12) == 0:
                    progress(min(index / max(count, 1), 1.0))
            index += 1
        progress(1.0)
        return centers
    finally:
        cap.release()


def parse_centers(text, fps, count):
    try:
        centers = sorted(float(s.strip()) for s in text.replace('\n', ',').split(',') if s.strip())
    except ValueError as exc:
        raise ValueError('Enter swing timestamps in seconds, separated by commas.') from exc
    if not centers or len(centers) > 100:
        raise ValueError('Enter between 1 and 100 swing timestamps.')
    if any(not valid_center(t, fps, count) for t in centers):
        raise ValueError('Each swing center must have at least 0.4 seconds of video on both sides.')
    if any(b - a < 0.8 for a, b in zip(centers, centers[1:])):
        raise ValueError('Use timestamps at least 0.8 seconds apart to avoid duplicate shot windows.')
    return centers


def analyze_shots(path, fps, count, centers, device, threshold, batch_id, source_name, player_name, progress):
    model = cached_classifier(str(DEFAULT_WEIGHTS), DEFAULT_WEIGHTS.stat().st_mtime_ns, device)
    rows = []
    for i, center in enumerate(centers, 1):
        buffer = read_window(path, fps, count, center)
        sampled = sample_window(buffer, center)
        row = dict(shot_id=f'{batch_id}-{i:03d}', shot_number=i,
                   source=source_name, player=player_name, video_seconds=round(center, 3),
                   analysis_time=datetime.now().astimezone().isoformat(timespec='seconds'),
                   shot='Unclassified', confidence=None, status='Insufficient frames',
                   top2='', top2_confidence=None, top3='', top3_confidence=None,
                   clip='', duration_seconds=None, browser_ready=False, preview='', error='')
        if sampled is not None:
            predictions = predict(model, sampled, device)
            label, score = predictions[0]
            row.update(shot=label, confidence=round(score, 2),
                       status='Confirmed prediction' if score >= threshold else 'Uncertain',
                       top2=predictions[1][0], top2_confidence=round(predictions[1][1], 2),
                       top3=predictions[2][0], top3_confidence=round(predictions[2][1], 2))
        else:
            row['error'] = 'Need 16 distinct frames within the 0.8-second window; use 25/30/60 FPS video.'
        # Keep a replay even for an uncertain / unclassified candidate.
        stem = ''.join(c if c.isalnum() else '_' for c in row['shot'].lower())
        dest = ROOT / 'clips' / 'uploaded' / batch_id / f'{i:03d}_{center:08.3f}s_{stem}.mp4'
        try:
            duration, ready = save_shot_clip(buffer, center, dest)
            row.update(clip=str(dest.relative_to(ROOT)), duration_seconds=duration, browser_ready=ready)
        except Exception as exc:
            row['error'] += f' | Clip: {exc}'
        if buffer:
            preview = ROOT / 'best_shots' / 'uploaded' / batch_id / f'{i:03d}_swing.jpg'
            preview.parent.mkdir(parents=True, exist_ok=True)
            middle = min(buffer, key=lambda item: abs(item[0] - center))[1]
            if cv2.imwrite(str(preview), middle):
                row['preview'] = str(preview.relative_to(ROOT))
        rows.append(row)
        progress(i / len(centers))
    csv_path = ROOT / 'data' / 'uploaded_shots' / f'{batch_id}.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return rows, str(csv_path.relative_to(ROOT))


def existing_backend(row):
    """Optional: existing backend handles technique only, not local shot label."""
    path = ROOT / row['clip']
    with path.open('rb') as file:
        response = requests.post('http://127.0.0.1:8000/analyze-video',
                                 files={'file': (path.name, file, 'video/mp4')}, timeout=(5, 180))
    response.raise_for_status()
    result = response.json()
    if not isinstance(result, dict):
        raise ValueError('Backend response is not a JSON object.')
    return result


def render_results(rows):
    import altair as alt
    df = pd.DataFrame(rows)
    c1, c2, c3 = st.columns(3)
    c1.metric('Analyzed shot events', len(df))
    c2.metric('Above confidence threshold', int(df['status'].eq('Confirmed prediction').sum()))
    c3.metric('Saved videos', int(df['clip'].fillna('').ne('').sum()))
    st.caption('Above-threshold predictions are not independently verified shot labels.')
    chart = alt.Chart(df).mark_circle(size=100).encode(
        x=alt.X('video_seconds:Q', title='Time in uploaded video (seconds)'),
        y=alt.Y('shot:N', title='Predicted shot'),
        color=alt.Color('status:N', title='Prediction status'),
        tooltip=['source:N', 'shot_number:Q', 'video_seconds:Q', 'shot:N', 'confidence:Q', 'status:N']
    ).interactive()
    st.subheader('Shot timeline')
    st.altair_chart(chart, width='stretch')
    st.caption('Each video starts its own time axis at zero; filter by video in the table to compare separate uploads.')
    st.dataframe(df[['source', 'shot_number', 'video_seconds', 'shot', 'confidence', 'status', 'duration_seconds', 'clip', 'error']], hide_index=True, width='stretch')
    confirmed = df[df['status'].eq('Confirmed prediction')]
    if not confirmed.empty:
        st.subheader('Shot distribution')
        counts = confirmed.groupby('shot').size().rename('count').reset_index()
        st.bar_chart(counts, x='shot', y='count')
    st.download_button('Download shot data (CSV)', df.to_csv(index=False).encode(), 'shot_timeline.csv', 'text/csv')
    st.subheader('Shot replay and top 3 predictions')
    lookup = {r['shot_id']: r for r in rows}
    choice = st.selectbox('Select shot', list(lookup), format_func=lambda k: f"{lookup[k]['source']} | {lookup[k]['video_seconds']:.2f}s | {lookup[k]['shot']}", key='upload_replay')
    row = lookup[choice]
    st.write(f"**{row['shot']}** — {row['status']}")
    if row['confidence'] is not None:
        st.bar_chart(pd.DataFrame({'shot':[row['shot'], row['top2'], row['top3']], 'confidence':[row['confidence'],row['top2_confidence'],row['top3_confidence']]}), x='shot', y='confidence')
    if row['preview'] and (ROOT / row['preview']).is_file():
        st.image(str(ROOT / row['preview']), caption='Frame nearest swing midpoint (not a best-shot score)', width='stretch')
    clip_path = ROOT / row['clip'] if row['clip'] else None
    if clip_path and clip_path.is_file():
        if row['browser_ready']:
            st.video(str(clip_path))
        else:
            st.caption('MP4 saved; browser replay may require FFmpeg. Open downloaded clip in QuickTime/VLC.')
        st.download_button('Download this shot video', clip_path.read_bytes(), clip_path.name, 'video/mp4', key='dl_'+choice)
        if st.button('Run existing backend technique analysis for this shot', key='tech_'+choice):
            try:
                with st.spinner('Analyzing technique...'):
                    st.session_state.upload_tech[choice] = existing_backend(row)
            except (requests.RequestException, OSError, ValueError) as exc:
                st.error(f'Technique backend unavailable: {exc}. Local shot prediction remains saved.')
    technique = st.session_state.upload_tech.get(choice)
    if technique is not None:
        st.subheader('Technique analysis (existing backend)')
        st.caption('Experimental backend estimates. Local shot classification above remains the primary result.')
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [('Batting score','batting_score'),('Head stability','head_stability'),('Bat speed (estimate)','bat_speed'),('Footwork','footwork_score')]):
            col.metric(label, str(technique.get(key, 'N/A')))
        if technique.get('shot') and technique.get('shot') != row['shot']:
            st.warning(f"Backend classified this clip as {technique['shot']}; local classifier predicted {row['shot']}. Review the clip before relying on either result.")
        for title, key in [('Strengths','strengths'),('Weaknesses','weaknesses'),('Recommended drills','drills')]:
            st.write('**'+title+'**')
            for item in technique.get(key, []) or []:
                st.write(str(item))
        if st.button('Generate PDF technique report', key='pdf_'+choice):
            try:
                from backend.report_generator import create_report
                # Preserve backend technique fields; make the local shot result explicit.
                payload = dict(technique, shot=row['shot'] if row['status']=='Confirmed prediction' else 'Uncertain: '+row['shot'], confidence=row['confidence'] or 0)
                report = create_report(row['player'], payload)
                report = Path(report) if report else None
                if report and not report.is_absolute():
                    report = ROOT / report
                if not report or not report.is_file():
                    raise RuntimeError('PDF report file not found.')
                st.session_state.upload_pdfs[choice] = report.read_bytes()
            except Exception as exc:
                st.error(f'Existing report generator failed: {exc}')
        if choice in st.session_state.upload_pdfs:
            st.download_button('Download PDF report', st.session_state.upload_pdfs[choice], f'{choice}.pdf', 'application/pdf', key='pdfdl_'+choice)


def main():
    st.set_page_config(page_title='AI Cricket Coach', layout='wide')
    st.title('🏏 AI Cricket Coach')
    st.caption('Uploaded-video analysis | Local 15-class shot classifier')
    defaults = dict(upload_status='idle', upload_rows=[], upload_tech={}, upload_pdfs={}, upload_csv='', upload_scan={})
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    st.sidebar.header('Player Registration')
    name = st.sidebar.text_input('Name')
    age = st.sidebar.number_input('Age', min_value=10, max_value=60, value=20)
    role = st.sidebar.selectbox('Role', ['Batsman','Bowler','All Rounder','Wicket Keeper'])
    batting_style = st.sidebar.selectbox('Batting Style',['Right Hand','Left Hand'])
    academy = st.sidebar.text_input('Academy')
    device = st.sidebar.selectbox('Inference device', ['auto','cpu','mps'])
    device = ('mps' if torch.backends.mps.is_available() else 'cpu') if device == 'auto' else device
    threshold = st.sidebar.slider('Shot confidence threshold (%)', 0, 100, 70, 5)
    st.sidebar.caption(f'Device: {device} | Bat confidence: {BAT_CONF}')
    cols = st.columns(5)
    if cols[0].button('Start Session'):
        st.session_state.update(upload_status='running', upload_rows=[], upload_tech={}, upload_pdfs={}, upload_csv='', upload_scan={})
    if cols[1].button('Pause Analysis') and st.session_state.upload_status == 'running':
        st.session_state.upload_status='paused'
    if cols[2].button('Resume Analysis') and st.session_state.upload_status == 'paused':
        st.session_state.upload_status='running'
    if cols[3].button('End Session'):
        st.session_state.upload_status='ended'
    if cols[4].button('Save Report'):
        if st.session_state.upload_rows:
            dest=ROOT/'data'/'uploaded_shots'/f'session_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}.csv'
            dest.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(st.session_state.upload_rows).to_csv(dest,index=False)
            st.success(f'Saved: {dest.relative_to(ROOT)}')
        else:
            st.warning('No analyzed shots yet.')
    st.write(f"**Session status:** {st.session_state.upload_status.upper()}")
    video = st.file_uploader('Upload Batting Video', type=['mp4','mov','avi'])
    if video is not None:
        import hashlib
        raw = video.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        suffix = Path(video.name).suffix.lower()
        # Content-addressed local upload; keep replay and source separate.
        source = ROOT/'data'/'uploaded_videos'/f'{digest}{suffix}'
        source.parent.mkdir(parents=True,exist_ok=True)
        if not source.is_file() or source.stat().st_size != len(raw):
            source.write_bytes(raw)
        st.video(raw)
        try:
            fps,count=video_info(source)
        except Exception as exc:
            st.error(str(exc)); return
        duration=(count-1)/fps
        st.caption(f'Video: {duration:.2f}s | {fps:.2f} FPS (nominal) | {count} frames')
        if duration < 0.8:
            st.error('Video is too short for the trained 0.8-second window.'); return
        if fps < 20:
            st.warning('Low FPS may not provide 16 distinct frames per swing window.')
        mode=st.radio('Shot selection', ['Manual timestamps (recommended)','Automatic swing candidates (experimental)'])
        if mode.startswith('Automatic'):
            st.caption('Scans the video with the trained bat model and pose wrists. May miss swings or propose ordinary movements; review timestamps before classifying.')
            if st.button('Find swing candidates', disabled=st.session_state.upload_status in ('paused','ended')):
                if duration>300:
                    st.error('For automatic scanning, use a video under 5 minutes or select timestamps manually.')
                else:
                    bar=st.progress(0.0)
                    try:
                        centers=detect_swing_centers(source,fps,count,device,bar.progress)
                        st.session_state.upload_scan[digest]=centers
                        st.session_state.pop('centers_'+digest+'_auto',None)
                    except Exception as exc:
                        st.error(f'Automatic scan failed: {exc}')
                    finally:
                        bar.empty()
            suggested=st.session_state.upload_scan.get(digest,[])
            default=', '.join(f'{t:.3f}' for t in suggested)
            if not suggested:
                st.info('No swing candidates saved yet. Scan, or enter known swing timestamps manually.')
            key='centers_'+digest+'_auto'
        else:
            default=f'{duration/2:.3f}'
            key='centers_'+digest+'_manual'
            st.caption('Enter the actual middle of each swing, not the start of the video. For example: 2.4, 6.8, 11.2.')
        text=st.text_input('Swing timestamps (seconds, comma-separated)',value=default,key=key)
        st.caption('Each shot is classified from 0.4s before to 0.4s after its timestamp; replay includes up to 0.8s on either side. Classifier has no idle/no-shot class.')
        if st.button('Analyze selected shots',type='primary',disabled=st.session_state.upload_status in ('paused','ended')):
            bar=st.progress(0.0)
            try:
                centers=parse_centers(text,fps,count)
                if not DEFAULT_WEIGHTS.is_file():
                    raise FileNotFoundError(f'Missing shot checkpoint: {DEFAULT_WEIGHTS}')
                batch_id=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
                rows,csv=analyze_shots(source,fps,count,centers,device,threshold,batch_id,video.name,name,bar.progress)
                for row in rows:
                    row.update(age=int(age),role=role,batting_style=batting_style,academy=academy)
                pd.DataFrame(rows).to_csv(ROOT/csv,index=False)
                st.session_state.upload_rows.extend(rows)
                st.session_state.upload_csv=csv
                st.session_state.upload_status='running'
                st.success(f'Analyzed {len(rows)} shot event(s). CSV: {csv}')
            except Exception as exc:
                st.error(f'Analysis failed: {exc}')
            finally:
                bar.empty()
    if st.session_state.upload_rows:
        st.divider()
        render_results(st.session_state.upload_rows)
    st.caption('Uploaded video files, shot clips and CSVs are stored locally in this project. Live Camera uses its own page and session state.')


if __name__ == '__main__':
    main()
