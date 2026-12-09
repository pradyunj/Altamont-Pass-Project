import math

from altamont import config

CLEAR = "clear"
LOW = "low"
WATCH = "watch"
DANGER = "danger"


def closest_approach(x: float, y: float, vx: float, vy: float):
    rel_x = x - config.TURBINE_CENTER[0]
    rel_y = y - config.TURBINE_CENTER[1]
    speed_sq = vx ** 2 + vy ** 2
    if speed_sq < 1e-9:
        return math.hypot(rel_x, rel_y), 0.0

    t = max(0.0, -(rel_x * vx + rel_y * vy) / speed_sq)
    return math.hypot(rel_x + vx * t, rel_y + vy * t), t


def impact_point(flight: dict):
    if math.isinf(flight["ttc"]):
        return None
    return flight["x"] + flight["vx"] * flight["ttc"], flight["y"] + flight["vy"] * flight["ttc"]


def make_check(label: str, passed: bool, value: str) -> dict:
    return {"label": label, "passed": passed, "value": value}


def threat_checks(target: dict, flight: dict) -> list:
    inside = flight["distance"] <= config.ROTOR_RADIUS_PX
    crosses = inside or not math.isinf(flight["ttc"])
    soon = inside or flight["ttc"] <= config.TTC_CRITICAL_S
    steady = inside or flight["tortuosity"] >= config.TORTUOSITY_THRESHOLD

    if target["name"] == config.UNIDENTIFIED_BIRD[0]:
        species = "too far to identify"
    elif not target["protected"]:
        species = "not protected"
    elif target["name"] in config.LOOKALIKES:
        species = "maybe an eagle"
    else:
        species = target["name"].lower()

    if inside:
        path, timing = "already inside", "now"
    elif crosses:
        path, timing = "on course", f"{flight['ttc']:.0f} s"
    else:
        miss, _ = closest_approach(flight["x"], flight["y"], flight["vx"], flight["vy"])
        path, timing = f"misses by {miss - config.ROTOR_RADIUS_PX:.0f} px", "never"

    confirmed = target.get("confirmed", True)
    return [
        make_check("Seen more than once", confirmed, "confirmed" if confirmed else "checking"),
        make_check("Protected species", target["protected"], species),
        make_check("Path crosses the blades", crosses, path),
        make_check(f"Arrives within {config.TTC_CRITICAL_S:.0f} s", soon, timing),
        make_check("Flying steadily", steady, f"{flight['tortuosity'] * 100:.0f}% straight"),
    ]


def risk_score(target: dict, flight: dict) -> float:
    if not target["protected"]:
        return 0.1
    if flight["distance"] <= config.ROTOR_RADIUS_PX:
        return 1.0
    if math.isinf(flight["ttc"]):
        return 0.2

    urgency = max(0.0, min(1.0, 1 - flight["ttc"] / config.TTC_WARNING_S))
    score = 0.35 + 0.65 * urgency
    if flight["tortuosity"] < config.TORTUOSITY_THRESHOLD:
        score *= 0.6
    return score


def assess(target, flight, curtailing: bool, hold_left: float) -> dict:
    result = {"level": CLEAR, "risk": 0.0, "headline": "All clear", "detail": "No birds in view. Turbine running normally.",
              "checks": [], "impact": None}

    if target is not None and flight is not None:
        result["checks"] = threat_checks(target, flight)
        result["risk"] = risk_score(target, flight)
        result["impact"] = impact_point(flight)

    name = target["name"] if target is not None else "Bird"

    if curtailing:
        result["level"] = DANGER
        result["risk"] = max(result["risk"], 0.75)
        result["headline"] = "Slowing turbine"
        if target is None or flight is None:
            result["detail"] = f"Bird just left view. Holding blades slow for {hold_left:.0f} more s."
        elif flight["distance"] <= config.ROTOR_RADIUS_PX:
            result["detail"] = f"{name} is inside the blade sweep."
        elif result["impact"] is not None:
            result["detail"] = f"{name} could reach the blades in {flight['ttc']:.0f} s."
        else:
            result["detail"] = f"{name} was on course for the blades. Holding to be safe."
    elif target is None:
        pass
    elif not target["protected"]:
        result["level"] = LOW
        result["headline"] = f"{name} spotted"
        result["detail"] = "Not a protected species. Turbine keeps running."
    else:
        result["level"] = WATCH
        result["headline"] = f"Watching {name.lower()}" if name not in config.LOOKALIKES else "Watching bird"
        confirmed, _, crosses, soon, steady = (c["passed"] for c in result["checks"])
        if not confirmed:
            result["detail"] = "Just appeared. Waiting for a second look before acting."
        elif name in config.LOOKALIKES:
            result["detail"] = "Not sure yet if it's an eagle. Treating it as one."
        elif name == config.UNIDENTIFIED_BIRD[0]:
            result["detail"] = "Too far to identify. Treating it as a possible eagle."
        elif not crosses:
            result["detail"] = "Its path misses the blades. No action needed."
        elif not soon:
            result["detail"] = f"On course, {flight['ttc']:.0f} s away. Slows if under {config.TTC_CRITICAL_S:.0f} s."
        elif not steady:
            result["detail"] = "Circling, not flying straight at the blades yet."
        else:
            result["detail"] = "On course for the blades."

    return result
