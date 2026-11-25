import math

import cv2
import numpy as np

from altamont import config

SIDEBAR_WIDTH = 360
BANNER_HEIGHT = 74
PREDICT_SECONDS = 1.5
MAX_ARROW_PX = 220

WHITE = (255, 255, 255)
GRAY = (160, 160, 160)
DARK = (40, 40, 40)
PANEL = (28, 28, 28)
RED = (60, 60, 235)
AMBER = (40, 175, 245)
GREEN = (90, 200, 90)
BLUE = (230, 170, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOLD = cv2.FONT_HERSHEY_DUPLEX


def status_text(monitor):
    target = monitor.target
    flight = monitor.flight

    if monitor.curtailing:
        if target is None or flight is None:
            return "SLOWING TURBINE", f"Bird just left view - keeping blades slow for {monitor.switch.hold_left:.0f} more s", RED
        if flight["distance"] <= config.ROTOR_RADIUS_PX:
            return "SLOWING TURBINE", f"{target['name']} is inside the blade area", RED
        if not math.isinf(flight["ttc"]):
            return "SLOWING TURBINE", f"{target['name']} could reach the blades in {flight['ttc']:.0f} s", RED
        return "SLOWING TURBINE", f"{target['name']} was heading for the blades - holding to be safe", RED

    if target is None:
        return "ALL CLEAR", "No birds in view - turbine running normally", GREEN

    if not target["protected"]:
        return f"BIRD SPOTTED: {target['name'].upper()}", "Not a protected species - turbine keeps running", AMBER

    if target["name"] in config.LOOKALIKES:
        detail = "Not sure yet if it's an eagle - watching it closely"
    elif flight is None or math.isinf(flight["ttc"]):
        detail = "Flying away from the blades - turbine keeps running"
    elif flight["tortuosity"] < config.TORTUOSITY_THRESHOLD:
        detail = "Circling, not heading for the blades yet"
    else:
        detail = f"Would reach the blades in {flight['ttc']:.0f} s - watching"
    return f"WATCHING: {target['name'].upper()}", detail, AMBER


def put(img, text, x, y, color=WHITE, size=0.5, font=FONT, thick=1):
    cv2.putText(img, text, (x, y), font, size, color, thick, cv2.LINE_AA)


def bar(img, x, y, w, fraction, color, h=10):
    fraction = max(0.0, min(1.0, fraction))
    cv2.rectangle(img, (x, y), (x + w, y + h), DARK, -1)
    if fraction > 0:
        cv2.rectangle(img, (x, y), (x + int(w * fraction), y + h), color, -1)


def shade(img, x1, y1, x2, y2, color, alpha):
    roi = img[y1:y2, x1:x2]
    cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0, dst=roi)


class Dashboard:
    def __init__(self):
        self.width = config.FRAME_WIDTH + SIDEBAR_WIDTH
        self.left = config.FRAME_WIDTH + 24
        self.inner = SIDEBAR_WIDTH - 48
        self.rotor_angle = 0.0

        self.blank = np.zeros((config.FRAME_HEIGHT, self.width, 3), np.uint8)
        self.blank[:, config.FRAME_WIDTH:] = PANEL
        put(self.blank, "Altamont Pass Bird Monitor", self.left, 40, WHITE, 0.62, BOLD)
        put(self.blank, "Slows the turbine when an eagle flies at it", self.left, 62, GRAY, 0.42)
        for y, heading in [(105, "WHAT THE CAMERA SEES"), (245, "WHERE IT'S GOING"), (385, "THE TURBINE")]:
            put(self.blank, heading, self.left, y, BLUE, 0.45, BOLD)
            cv2.line(self.blank, (self.left, y + 8), (self.left + self.inner, y + 8), DARK, 1)
        put(self.blank, "0 deg = blades catch the wind", self.left + 105, 538, GRAY, 0.36)
        put(self.blank, "90 deg = feathered (nearly stopped)", self.left + 105, 556, GRAY, 0.36)
        self.canvas = self.blank.copy()

    def draw_video(self, monitor):
        img = self.canvas
        target = monitor.target
        flight = monitor.flight
        zone_color = RED if monitor.curtailing else WHITE

        if monitor.curtailing:
            cx, cy = config.TURBINE_CENTER
            r = config.ROTOR_RADIUS_PX
            x1, y1 = max(0, cx - r), max(0, cy - r)
            x2, y2 = min(config.FRAME_WIDTH, cx + r), min(config.FRAME_HEIGHT, cy + r)
            mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
            cv2.circle(mask, (cx - x1, cy - y1), r, 255, -1)
            roi = img[y1:y2, x1:x2]
            tinted = cv2.addWeighted(roi, 0.75, np.full_like(roi, RED), 0.25, 0)
            roi[mask > 0] = tinted[mask > 0]

        cv2.circle(img, config.TURBINE_CENTER, config.ROTOR_RADIUS_PX, zone_color, 2, cv2.LINE_AA)
        label_x = config.TURBINE_CENTER[0] - 60
        label_y = config.TURBINE_CENTER[1] + config.ROTOR_RADIUS_PX - 12
        cv2.rectangle(img, (label_x - 8, label_y - 22), (label_x + 128, label_y + 8), (0, 0, 0), -1)
        put(img, "blade area", label_x, label_y, zone_color, 0.55, BOLD)

        trail = list(monitor.path.trail)
        for i in range(1, len(trail)):
            p1 = (int(trail[i - 1][0]), int(trail[i - 1][1]))
            p2 = (int(trail[i][0]), int(trail[i][1]))
            cv2.line(img, p1, p2, BLUE, 2, cv2.LINE_AA)

        if target is None:
            return

        x, y, w, h = target["bbox"]
        box_color = RED if monitor.curtailing else (AMBER if target["protected"] else GREEN)
        cv2.rectangle(img, (x, y), (x + w, y + h), box_color, 2)
        tag = f"{target['name']} {target['conf'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(tag, FONT, 0.55, 1)
        ty = max(BANNER_HEIGHT + th + 8, y)
        cv2.rectangle(img, (x, ty - th - 8), (x + tw + 8, ty), box_color, -1)
        put(img, tag, x + 4, ty - 5, (0, 0, 0), 0.55)

        if flight is not None:
            start = (int(flight["x"]), int(flight["y"]))
            dx, dy = flight["vx"] * PREDICT_SECONDS, flight["vy"] * PREDICT_SECONDS
            length = math.hypot(dx, dy)
            if length > MAX_ARROW_PX:
                dx, dy = dx * MAX_ARROW_PX / length, dy * MAX_ARROW_PX / length
            end = (int(start[0] + dx), int(start[1] + dy))
            if length > 15:
                cv2.arrowedLine(img, start, end, box_color, 2, cv2.LINE_AA, tipLength=0.15)

    def draw_banner(self, monitor):
        headline, detail, color = status_text(monitor)
        shade(self.canvas, 0, 0, config.FRAME_WIDTH, BANNER_HEIGHT, (0, 0, 0), 0.6)
        cv2.rectangle(self.canvas, (0, 0), (12, BANNER_HEIGHT), color, -1)
        put(self.canvas, headline, 28, 34, color, 0.95, BOLD, 2)
        put(self.canvas, detail, 28, 60, WHITE, 0.55)

    def draw_turbine_icon(self, cx, cy, radius, color):
        cv2.line(self.canvas, (cx, cy), (cx, cy + radius + 30), GRAY, 3)
        for k in range(3):
            angle = self.rotor_angle + k * 2 * math.pi / 3
            tip = (int(cx + radius * math.cos(angle)), int(cy + radius * math.sin(angle)))
            cv2.line(self.canvas, (cx, cy), tip, color, 4, cv2.LINE_AA)
        cv2.circle(self.canvas, (cx, cy), 5, WHITE, -1)

    def draw_sidebar(self, monitor, fps: float, mode: str):
        img = self.canvas
        x = self.left
        target = monitor.target
        flight = monitor.flight
        turbine = monitor.turbine

        if target is None:
            put(img, "No bird right now", x, 140, GRAY, 0.55)
            put(img, "Scanning the sky...", x, 166, GRAY, 0.45)
        else:
            put(img, target["name"], x, 140, WHITE, 0.65, BOLD)
            if target["protected"]:
                put(img, "Protected - can stop the turbine", x, 165, AMBER, 0.45)
            else:
                put(img, "Not protected - ignored", x, 165, GRAY, 0.45)
            put(img, f"How sure the AI is: {target['conf'] * 100:.0f}%", x, 195, WHITE, 0.45)
            bar(img, x, 205, self.inner, target["conf"], GREEN if target["conf"] >= 0.5 else AMBER)

        if flight is None:
            put(img, "Nothing to track", x, 280, GRAY, 0.5)
        else:
            if flight["distance"] <= config.ROTOR_RADIUS_PX:
                put(img, "Inside the blade area!", x, 280, RED, 0.6, BOLD)
            elif math.isinf(flight["ttc"]):
                put(img, "Not heading for the blades", x, 280, GREEN, 0.55)
            else:
                ttc_color = RED if flight["ttc"] <= config.TTC_CRITICAL_S else AMBER
                put(img, f"Reaches blades in {flight['ttc']:.1f} s", x, 280, ttc_color, 0.6, BOLD)
                bar(img, x, 290, self.inner, 1 - flight["ttc"] / config.TTC_WARNING_S, ttc_color)

            if flight["tortuosity"] >= 0.8:
                put(img, "Flying in a straight line", x, 330, WHITE, 0.45)
            elif flight["tortuosity"] >= config.TORTUOSITY_THRESHOLD:
                put(img, "Flying a curving path", x, 330, WHITE, 0.45)
            else:
                put(img, "Circling around", x, 330, WHITE, 0.45)
            put(img, f"Path straightness: {flight['tortuosity'] * 100:.0f}%", x, 352, GRAY, 0.4)

        blade_color = RED if monitor.curtailing else GREEN
        self.draw_turbine_icon(x + 45, 460, 38, blade_color)
        state = "Slowing down" if monitor.curtailing else "Running normally"
        put(img, state, x + 105, 430, blade_color, 0.55, BOLD)
        put(img, f"Rotor: {turbine.rpm:.1f} rpm", x + 105, 458, WHITE, 0.45)
        bar(img, x + 105, 466, self.inner - 105, turbine.rpm / config.NOMINAL_RPM, blade_color, 8)
        put(img, f"Blade angle: {turbine.pitch:.0f} deg", x + 105, 500, WHITE, 0.45)
        bar(img, x + 105, 508, self.inner - 105, turbine.feather_fraction(), blade_color, 8)

        put(img, f"Times slowed so far: {monitor.switch.events}", x, 600, WHITE, 0.45)

        put(img, f"{fps:.0f} frames/s   {mode}", x, config.FRAME_HEIGHT - 40, GRAY, 0.38)
        put(img, "Press Q to quit", x, config.FRAME_HEIGHT - 18, GRAY, 0.38)

    def draw(self, frame, fps: float, mode: str, monitor, dt: float):
        self.rotor_angle += monitor.turbine.rpm / 60 * 2 * math.pi * dt
        np.copyto(self.canvas, self.blank)
        self.canvas[:, :config.FRAME_WIDTH] = frame

        self.draw_video(monitor)
        self.draw_banner(monitor)
        self.draw_sidebar(monitor, fps, mode)
        return self.canvas
