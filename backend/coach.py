def generate_report(data):

    tips = []

    if data.get("head_stability", 100) < 80:
        tips.append(
            "Keep your head still."
        )

    if data.get("bat_speed", 100) < 10:
        tips.append(
            "Increase bat swing speed."
        )

    if data.get("footwork_score", 100) < 70:
        tips.append(
            "Improve front foot movement."
        )

    return tips