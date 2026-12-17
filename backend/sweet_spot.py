def sweet_spot_score(
    bat_center_x,
    ball_x
):

    distance = abs(
        bat_center_x - ball_x
    )

    score = max(
        0,
        100 - distance
    )

    return round(score)