def classify_length(ball_y):

    if ball_y > 500:
        return "Yorker"

    elif ball_y > 400:
        return "Full Length"

    elif ball_y > 300:
        return "Good Length"

    elif ball_y > 200:
        return "Short Ball"

    return "Bouncer"