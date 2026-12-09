import math
import unittest

from altamont import config
from altamont.detection import compute_iou, pick_target, vote_label
from altamont.risk import assess, closest_approach
from altamont.kinematics import CurtailSwitch, FlightPath, compute_tortuosity, is_threat, time_to_collision
from altamont.turbine import Turbine

CX, CY = config.TURBINE_CENTER
R = config.ROTOR_RADIUS_PX


def bird(bbox, name="Eagle", protected=True, conf=0.5):
    return {"bbox": bbox, "name": name, "protected": protected, "conf": conf}


class TestTimeToCollision(unittest.TestCase):
    def test_flying_straight_at_rotor(self):
        self.assertAlmostEqual(time_to_collision(CX - R - 100, CY, 50, 0), 2.0)

    def test_flying_away(self):
        self.assertTrue(math.isinf(time_to_collision(CX - R - 100, CY, -50, 0)))

    def test_flying_past_rotor(self):
        self.assertTrue(math.isinf(time_to_collision(CX - R - 100, CY - R - 10, 50, 0)))

    def test_already_inside(self):
        self.assertEqual(time_to_collision(CX, CY, 0, 0), 0.0)

    def test_not_moving(self):
        self.assertTrue(math.isinf(time_to_collision(0, 0, 0, 0)))


class TestTortuosity(unittest.TestCase):
    def test_straight_line(self):
        self.assertAlmostEqual(compute_tortuosity([(i, 2 * i) for i in range(10)]), 1.0)

    def test_full_circle(self):
        points = [(math.cos(i / 10 * 2 * math.pi), math.sin(i / 10 * 2 * math.pi)) for i in range(11)]
        self.assertLess(compute_tortuosity(points), 0.05)

    def test_not_enough_points(self):
        self.assertEqual(compute_tortuosity([(0, 0), (5, 5)]), 1.0)


class TestFlightPath(unittest.TestCase):
    def test_velocity_estimate(self):
        path = FlightPath()
        for i in range(60):
            flight = path.update(100 + 3 * i, 200, 1 / 30)
        self.assertAlmostEqual(flight["vx"], 90, delta=10)
        self.assertAlmostEqual(flight["vy"], 0, delta=5)

    def test_short_dropout_keeps_trail(self):
        path = FlightPath()
        for i in range(10):
            path.update(100 + 3 * i, 200, 1 / 30)
        path.lost(0.1)
        path.update(140, 200, 1 / 30)
        self.assertEqual(len(path.trail), 11)

    def test_long_dropout_resets(self):
        path = FlightPath()
        for i in range(10):
            path.update(100 + 3 * i, 200, 1 / 30)
        path.lost(config.LOST_TARGET_S + 0.1)
        self.assertEqual(len(path.trail), 0)


class TestCurtail(unittest.TestCase):
    def test_holds_then_releases(self):
        switch = CurtailSwitch(hold_s=1.0)
        self.assertTrue(switch.update(True, 0.1))
        self.assertTrue(switch.update(False, 0.5))
        self.assertFalse(switch.update(False, 0.6))
        self.assertEqual(switch.events, 1)

    def test_only_protected_birds(self):
        flight = FlightPath().update(CX, CY, 1 / 30)
        self.assertFalse(is_threat(False, flight))
        self.assertTrue(is_threat(True, flight))


class TestDetection(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(compute_iou((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)
        self.assertEqual(compute_iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)

    def test_keeps_same_bird(self):
        a = bird((0, 0, 10, 10), conf=0.5)
        b = bird((100, 100, 10, 10), conf=0.9)
        self.assertIs(pick_target([a, b], (1, 1, 10, 10)), a)
        self.assertIs(pick_target([a, b], None), b)

    def test_prefers_protected(self):
        a = bird((0, 0, 10, 10), conf=0.4)
        b = bird((100, 100, 10, 10), "Vulture", False, 0.9)
        self.assertIs(pick_target([a, b], None), a)

    def test_label_vote_stays_steady(self):
        votes = {}
        box = (0, 0, 10, 10)
        vote_label(votes, bird(box, "Eagle", True, 0.8))
        vote_label(votes, bird(box, "Eagle", True, 0.7))
        result = vote_label(votes, bird(box, "Raven / Hawk", False, 0.9))
        self.assertEqual(result["name"], "Eagle")
        self.assertTrue(result["protected"])
        self.assertEqual(result["conf"], 0.9)

    def test_lookalike_protected_until_settled(self):
        votes = {}
        box = (0, 0, 10, 10)
        self.assertTrue(vote_label(votes, bird(box, "Raven / Hawk", False, 0.9))["protected"])
        self.assertTrue(vote_label(votes, bird(box, "Raven / Hawk", False, 0.9))["protected"])
        self.assertFalse(vote_label(votes, bird(box, "Raven / Hawk", False, 0.9))["protected"])

    def test_small_bird_never_protected(self):
        result = vote_label({}, bird((0, 0, 10, 10), "Other bird", False, 0.9))
        self.assertFalse(result["protected"])


def flight_at(x, y, vx, vy, tortuosity=0.9):
    dist = math.hypot(x - config.TURBINE_CENTER[0], y - config.TURBINE_CENTER[1])
    return {"x": x, "y": y, "vx": vx, "vy": vy, "tortuosity": tortuosity,
            "ttc": time_to_collision(x, y, vx, vy), "distance": dist}


class TestRisk(unittest.TestCase):
    def test_checks_match_threat_rule(self):
        cx, cy = config.TURBINE_CENTER
        cases = [flight_at(cx - 400, cy, 30, 0), flight_at(cx - 400, cy, -30, 0), flight_at(cx - 400, cy, 30, 0, 0.2),
                 flight_at(cx - 900, cy, 10, 0), flight_at(cx, cy, 0, 0), flight_at(cx - 400, cy - 400, 30, 0)]
        for protected in (True, False):
            target = bird((0, 0, 10, 10), "Eagle" if protected else "Other bird", protected, 0.9)
            for flight in cases:
                result = assess(target, flight, False, 0.0)
                all_pass = all(c["passed"] for c in result["checks"])
                self.assertEqual(all_pass, is_threat(protected, flight))

    def test_closest_approach(self):
        cx, cy = config.TURBINE_CENTER
        miss, t = closest_approach(cx - 500, cy - 300, 50, 0)
        self.assertAlmostEqual(miss, 300)
        self.assertAlmostEqual(t, 10)

    def test_identified_label_beats_unidentified(self):
        votes = {}
        box = (0, 0, 10, 10)
        for _ in range(3):
            vote_label(votes, bird(box, "Unidentified bird", True, 0.9))
        result = vote_label(votes, bird(box, "Eagle", True, 0.4))
        self.assertEqual(result["name"], "Eagle")

    def test_unidentified_bird_explained(self):
        cx, cy = config.TURBINE_CENTER
        far = bird((0, 0, 10, 10), "Unidentified bird", True, 0.8)
        far["confirmed"] = True
        result = assess(far, flight_at(cx - 400, cy, 10, 0), False, 0.0)
        self.assertEqual(result["checks"][1]["value"], "too far to identify")

    def test_unconfirmed_bird_cannot_trigger(self):
        votes = {}
        first = vote_label(votes, bird((0, 0, 10, 10)))
        self.assertFalse(first["confirmed"])
        self.assertTrue(vote_label(votes, bird((0, 0, 10, 10)))["confirmed"])
        cx, cy = config.TURBINE_CENTER
        result = assess(first, flight_at(cx - 300, cy, 60, 0), False, 0.0)
        self.assertFalse(all(c["passed"] for c in result["checks"]))

    def test_levels(self):
        cx, cy = config.TURBINE_CENTER
        self.assertEqual(assess(None, None, False, 0.0)["level"], "clear")
        self.assertEqual(assess(None, None, True, 3.0)["level"], "danger")
        small = bird((0, 0, 10, 10), "Other bird", False, 0.9)
        self.assertEqual(assess(small, flight_at(cx - 400, cy, 30, 0), False, 0.0)["level"], "low")
        eagle = bird((0, 0, 10, 10))
        result = assess(eagle, flight_at(cx - 400, cy, 30, 0), False, 0.0)
        self.assertEqual(result["level"], "watch")
        self.assertIsNotNone(result["impact"])


class TestTurbine(unittest.TestCase):
    def test_pitch_rate_limit(self):
        turbine = Turbine()
        turbine.set_feathered(True)
        turbine.step(1.0)
        self.assertAlmostEqual(turbine.pitch, config.PITCH_RATE_MAX_DEG_S)

    def test_feathers_and_slows_down(self):
        turbine = Turbine()
        turbine.set_feathered(True)
        for _ in range(3000):
            turbine.step(0.02)
        self.assertAlmostEqual(turbine.pitch, config.PITCH_FEATHERED_DEG, delta=0.5)
        self.assertLess(turbine.rpm, config.FEATHERED_RPM + 0.5)


if __name__ == "__main__":
    unittest.main()
