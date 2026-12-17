def calculate_shot_quality(
    bat_speed,
    head_stability,
    footwork_score,
    confidence
):

    timing_score = min(
        100,
        confidence
    )

    power_score = min(
        100,
        bat_speed
    )

    balance_score = (
        head_stability * 0.6
        +
        footwork_score * 0.4
    )

    overall_score = (
        timing_score * 0.3
        +
        power_score * 0.3
        +
        balance_score * 0.4
    )

    return {
        "timing": round(timing_score),
        "power": round(power_score),
        "balance": round(balance_score),
        "overall": round(overall_score)
    }