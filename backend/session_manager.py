import csv
from datetime import datetime

CSV_FILE = "data/sessions.csv"

def save_session(
    video_name,
    shot_name,
    confidence,
    batting_score,
    head_stability,
    bat_speed,
    footwork_score,
    stride_length,
    timing_score,
    sweet_spot,
    injury_risk
):

    with open(
        CSV_FILE,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            datetime.now(),
            video_name,
            shot_name,
            confidence,
            batting_score,
            head_stability,
            bat_speed,
            footwork_score,
            stride_length,
            timing_score,
            sweet_spot,
            injury_risk
        ])