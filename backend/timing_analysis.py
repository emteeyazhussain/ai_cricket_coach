def timing_score(
    bat_x,
    ball_x
):

    distance = abs(
        bat_x - ball_x
    )

    if distance < 30:
        return "Perfect", 100

    elif distance < 60:
        return "Good", 80

    elif distance < 100:
        return "Late", 60

    return "Poor", 30