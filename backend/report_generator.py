
import os

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet


# Project root: ai-cricket-coach/
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")


def create_report(player_name, result, output_file=None):
    # Ensure the output folder exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Always use an absolute PDF path by default
    if output_file is None:
        output_file = os.path.join(
            OUTPUT_DIR,
            "report.pdf"
        )

    output_file = os.path.abspath(output_file)

    # Ensure the actual destination folder exists too
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    styles = getSampleStyleSheet()
    content = [
        Paragraph("AI Cricket Coach Report", styles["Title"]),
        Spacer(1, 20),
        Paragraph(f"Player: {player_name or 'Unknown'}", styles["Normal"]),
        Paragraph(
            f"Shot: {result.get('shot', 'Unknown')}",
            styles["Normal"]
        ),
        Paragraph(
            f"Confidence: {result.get('confidence', 0)}%",
            styles["Normal"]
        ),
        Paragraph(
            f"Batting Score: {result.get('batting_score', 0)}",
            styles["Normal"]
        ),
        Paragraph(
            f"Head Stability: {result.get('head_stability', 0)}",
            styles["Normal"]
        ),
        Paragraph(
            f"Bat Speed: {result.get('bat_speed', 0)}",
            styles["Normal"]
        ),
        Paragraph(
            f"Footwork Score: {result.get('footwork_score', 0)}",
            styles["Normal"]
        )
    ]

    doc = SimpleDocTemplate(output_file)
    doc.build(content)

    return output_file
