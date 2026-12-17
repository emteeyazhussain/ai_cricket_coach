def impact_point(
    bat_x,
    ball_x
):

    distance = abs(
        bat_x - ball_x
    )

    if distance < 20:
        return "Middle"

    elif distance < 50:
        return "Near Sweet Spot"

    return "Edge"

def impact_point(bat_center_x, ball_x):
    """Calculates the impact point quality based on bat and ball x-coordinates."""
    if bat_center_x is None or ball_x is None:
        return "N/A"
    
    diff = abs(bat_center_x - ball_x)
    if diff < 15:
        return "Center"
    elif diff < 35:
        return "Off-Center"
    else:
        return "Edge"