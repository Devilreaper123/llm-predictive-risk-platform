def get_risk_bucket(prob: float) -> str:
    """
    Convert distress probability into a categorical risk bucket.
    Adjust thresholds as needed.
    """
    if prob >= 0.75:
        return "High"
    elif prob >= 0.50:
        return "Medium"
    else:
        return "Low"
