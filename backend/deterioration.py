SMART_FIELDS = {
    "smart_5_raw": "SMART 5 (reallocated sectors)",
    "smart_197_raw": "SMART 197 (pending sectors)",
    "smart_198_raw": "SMART 198 (uncorrectable sectors)",
}
SCORE_DROP = 0.05


def severity(score):
    if score < -0.15:
        return "Critical"
    if score < -0.05:
        return "Warning"
    return "Normal"


def analyze(current, previous):
    score = current["anomaly_score"]
    previous_score = previous["anomaly_score"] if previous else None
    score_change = score - previous_score if previous else None
    score_dropped = previous is not None and score_change <= -SCORE_DROP
    changes = {}
    indicators = []
    for field, label in SMART_FIELDS.items():
        before = previous["telemetry"].get(field) if previous else None
        after = current["telemetry"].get(field)
        delta = after - before if before is not None and after is not None else None
        changes[field] = {"label": label, "previous": before, "current": after, "change": delta}
        if delta is not None and delta > 0:
            indicators.append(f"{label} increased by {delta:g}.")

    adverse_smart = bool(indicators)
    if score_dropped:
        indicators.append("Anomaly score fell by at least 0.05.")
    severe = adverse_smart and score_dropped
    if severe or severity(score) == "Critical":
        recommendation = (
            "Verify backups, investigate drive integrity, and assess whether replacement is needed."
        )
    elif adverse_smart or score_dropped or severity(score) == "Warning":
        recommendation = "Verify backups and monitor the affected SMART attributes and score trend."
    else:
        recommendation = "Continue routine SMART monitoring."

    return {
        "severe": severe,
        "previous_date": previous["telemetry_date"] if previous else None,
        "previous_severity": severity(previous_score) if previous else None,
        "previous_score": previous_score,
        "score_change": score_change,
        "smart_changes": changes,
        "indicators": indicators,
        "recommendation": recommendation,
    }
