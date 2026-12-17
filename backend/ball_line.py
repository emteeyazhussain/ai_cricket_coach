def classify_line(ball_x, frame_width):

    center = frame_width / 2

    if ball_x < center - 200:
        return "Outside Off"

    elif ball_x < center - 75:
        return "Off Stump"

    elif ball_x < center + 75:
        return "Middle"

    elif ball_x < center + 200:
        return "Leg Stump"

    return "Outside Leg"