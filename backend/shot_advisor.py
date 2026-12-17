def shot_advisor(
    timing,
    sweet_spot,
    impact
):

    if timing == "Perfect" and sweet_spot > 80:
        return "Excellent Shot"

    if impact == "Edge":
        return "Watch bat face alignment"

    return "Needs Improvement"
 