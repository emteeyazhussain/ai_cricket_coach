def detect_injury_risk(
    head_stability,
    footwork_score,
    knee_angle
):

    reasons = []

    if head_stability < 60:
        reasons.append("Head instability")

    if footwork_score < 60:
        reasons.append("Poor footwork")

    if knee_angle < 70:
        reasons.append("Knee collapse risk")

    if len(reasons) == 0:
        risk = "LOW"

    elif len(reasons) == 1:
        risk = "MEDIUM"

    else:
        risk = "HIGH"

    return risk, reasons