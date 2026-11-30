import math
import os
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from altamont import config
from altamont.risk import CLEAR, DANGER, LOW, WATCH, closest_approach

SIDEBAR_WIDTH = 400
PAD = 20
CARD_W = SIDEBAR_WIDTH - 2 * PAD
HISTORY_S = 20.0
HEAT_FIELD_SCALE = 1.9


def bgr(hex_color: str):
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


BG = bgr("#0F141A")
CARD = bgr("#18202A")
LINE = bgr("#2A3442")
TEXT = bgr("#ECEFF3")
MUTED = bgr("#8B97A6")
DIM = bgr("#4A5666")
HEAT_STOPS = [(0.0, bgr("#2EC4B6")), (0.45, bgr("#FFD166")), (0.7, bgr("#F4845F")), (1.0, bgr("#E63946"))]
LEVEL_COLOR = {CLEAR: HEAT_STOPS[0][1], LOW: MUTED, WATCH: HEAT_STOPS[1][1], DANGER: HEAT_STOPS[3][1]}

FONT_FILES = [
    ("/System/Library/Fonts/HelveticaNeue.ttc", {"regular": 0, "bold": 1, "medium": 10}),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", {"regular": 0, "bold": 0, "medium": 0}),
    ("C:/Windows/Fonts/segoeui.ttf", {"regular": 0, "bold": 0, "medium": 0}),
]


def heat_color(t: float):
    t = max(0.0, min(1.0, t))
    for (t0, c0), (t1, c1) in zip(HEAT_STOPS, HEAT_STOPS[1:]):
        if t <= t1:
            k = (t - t0) / (t1 - t0)
            return tuple(int(a + (b - a) * k) for a, b in zip(c0, c1))
    return HEAT_STOPS[-1][1]


HEAT_LUT = np.array([heat_color(i / 255) for i in range(256)], np.uint8)


def risk_word(risk: float) -> str:
    if risk < 0.15:
        return "None"
    if risk < 0.4:
        return "Low"
    if risk < 0.7:
        return "Elevated"
    return "High"


class Fonts:
    def __init__(self):
        self.cache = {}
        self.path, self.faces = None, None
        for path, faces in FONT_FILES:
            if os.path.exists(path):
                self.path, self.faces = path, faces
                break

    def get(self, size: int, weight: str = "regular"):
        key = (size, weight)
        if key not in self.cache:
            if self.path is None:
                self.cache[key] = ImageFont.load_default(size=size)
            else:
                self.cache[key] = ImageFont.truetype(self.path, size, index=self.faces[weight])
        return self.cache[key]


class TextLayer:
    """Collects text for one frame and draws it in a single Pillow pass (OpenCV's built-in fonts are hard to read).

    Positions and sizes are in screen points; they are multiplied by `scale` when drawn so text stays sharp on 2x displays.
    """

    def __init__(self, fonts: Fonts, scale: int = 1):
        self.fonts = fonts
        self.scale = scale
        self.items = []
        self.stamps = {}

    def font(self, size: float, weight: str = "regular"):
        return self.fonts.get(int(round(size * self.scale)), weight)

    def add(self, text: str, xy, color=TEXT, size: int = 15, weight: str = "regular", anchor: str = "la"):
        self.items.append((text, xy, color, size, weight, anchor))

    def width(self, text: str, size: int, weight: str = "regular") -> float:
        return self.font(size, weight).getlength(text) / self.scale

    def wrap(self, text: str, max_width: int, size: int, weight: str = "regular") -> list:
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and self.width(trial, size, weight) > max_width:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + [line] if line else lines

    def stamp(self, text: str, size: int, weight: str, anchor: str):
        key = (text, size, weight, anchor)
        if key not in self.stamps:
            if len(self.stamps) > 4000:
                self.stamps.clear()
            font = self.font(size, weight)
            left, top, right, bottom = font.getbbox(text, anchor=anchor)
            img = Image.new("L", (max(1, right - left), max(1, bottom - top)), 0)
            ImageDraw.Draw(img).text((-left, -top), text, fill=255, font=font, anchor=anchor)
            self.stamps[key] = (np.asarray(img, np.float32)[:, :, None] / 255.0, left, top)
        return self.stamps[key]

    def flush(self, canvas):
        """Blend each piece of text onto the canvas. Rendered text is cached, since most labels repeat every frame."""
        height, width = canvas.shape[:2]
        for text, (x, y), color, size, weight, anchor in self.items:
            mask, left, top = self.stamp(text, size, weight, anchor)
            x0, y0 = int(round(x * self.scale)) + left, int(round(y * self.scale)) + top
            x1, y1 = x0 + mask.shape[1], y0 + mask.shape[0]
            cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            m = mask[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            roi = canvas[cy0:cy1, cx0:cx1]
            roi[:] = (roi * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)
        self.items = []


class Pen:
    """OpenCV drawing in screen points. Every coordinate, radius and thickness is multiplied by `scale`."""

    def __init__(self, scale: int = 1):
        self.s = scale
        self.img = None

    def pt(self, x, y):
        return int(round(x * self.s)), int(round(y * self.s))

    def th(self, thickness: float) -> int:
        return max(1, int(round(thickness * self.s)))

    def line(self, p1, p2, color, thickness=1):
        cv2.line(self.img, self.pt(*p1), self.pt(*p2), color, self.th(thickness), cv2.LINE_AA)

    def circle(self, center, radius, color, thickness=-1):
        cv2.circle(self.img, self.pt(*center), int(round(radius * self.s)), color, -1 if thickness < 0 else self.th(thickness), cv2.LINE_AA)

    def rect(self, x1, y1, x2, y2, color):
        cv2.rectangle(self.img, self.pt(x1, y1), self.pt(x2, y2), color, -1)

    def poly(self, points, color):
        cv2.fillPoly(self.img, [np.array([self.pt(x, y) for x, y in points], np.int32)], color, cv2.LINE_AA)

    def rounded_rect(self, x1, y1, x2, y2, radius, color):
        (x1, y1), (x2, y2) = self.pt(x1, y1), self.pt(x2, y2)
        r = min(int(radius * self.s), (x2 - x1) // 2, (y2 - y1) // 2)
        cv2.rectangle(self.img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(self.img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
            cv2.circle(self.img, (cx, cy), r, color, -1, cv2.LINE_AA)

    def shade(self, x1, y1, x2, y2, color, alpha: float):
        (x1, y1), (x2, y2) = self.pt(x1, y1), self.pt(x2, y2)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.img.shape[1], x2), min(self.img.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = self.img[y1:y2, x1:x2]
        cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0, dst=roi)

    def dashed_line(self, p1, p2, color, thickness=2, dash=12, gap=8):
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if length < 1:
            return
        ux, uy = (p2[0] - p1[0]) / length, (p2[1] - p1[1]) / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            self.line((p1[0] + ux * pos, p1[1] + uy * pos), (p1[0] + ux * end, p1[1] + uy * end), color, thickness)
            pos += dash + gap

    def dashed_circle(self, center, radius, color, thickness=2, segments=72):
        step = 2 * math.pi / segments
        for k in range(0, segments, 2):
            a0, a1 = k * step, (k + 1) * step
            p0 = (center[0] + radius * math.cos(a0), center[1] + radius * math.sin(a0))
            p1 = (center[0] + radius * math.cos(a1), center[1] + radius * math.sin(a1))
            self.line(p0, p1, color, thickness)

    def bar(self, x, y, w, h, fraction, color):
        self.rounded_rect(x, y, x + w, y + h, h / 2, LINE)
        fill = w * max(0.0, min(1.0, fraction))
        if fill >= h:
            self.rounded_rect(x, y, x + fill, y + h, h / 2, color)


class Dashboard:
    def __init__(self, calibrated: bool = True, scale: int = 1):
        self.calibrated = calibrated
        self.scale = max(1, int(scale))
        self.width = config.FRAME_WIDTH + SIDEBAR_WIDTH
        self.x0 = config.FRAME_WIDTH + PAD
        self.video_size = (config.FRAME_WIDTH * self.scale, config.FRAME_HEIGHT * self.scale)
        self.fonts = Fonts()
        self.text = TextLayer(self.fonts, self.scale)
        self.pen = Pen(self.scale)
        self.rotor_angle = 0.0
        self.history = None

        self.layout = {"status": (70, 176), "risk": (188, 318), "why": (330, 512), "turbine": (524, 668)}
        self.build_heat_field()
        self.build_blank()
        self.canvas = self.blank.copy()

    def build_heat_field(self):
        s = self.scale
        cx, cy = config.TURBINE_CENTER[0] * s, config.TURBINE_CENTER[1] * s
        reach = int(config.ROTOR_RADIUS_PX * HEAT_FIELD_SCALE * s)
        x1, y1 = max(0, cx - reach), max(0, cy - reach)
        x2, y2 = min(self.video_size[0], cx + reach), min(self.video_size[1], cy + reach)
        self.field_box = (x1, y1, x2, y2)
        if x2 <= x1 or y2 <= y1:
            self.field_strength = None
            return

        ys, xs = np.mgrid[y1:y2, x1:x2].astype(np.float32)
        dist = np.hypot(xs - cx, ys - cy)
        inner = config.ROTOR_RADIUS_PX * 0.6 * s
        strength = np.clip((reach - dist) / (reach - inner), 0, 1) ** 1.6
        self.field_strength = strength
        self.field_color = HEAT_LUT[(strength * 255).astype(np.uint8)]

    def build_blank(self):
        s = self.scale
        self.blank = np.zeros((config.FRAME_HEIGHT * s, self.width * s, 3), np.uint8)
        self.blank[:] = BG
        pen = self.pen
        pen.img = self.blank
        pen.line((config.FRAME_WIDTH, 0), (config.FRAME_WIDTH, config.FRAME_HEIGHT), LINE, 1)

        for top, bottom in self.layout.values():
            pen.rounded_rect(self.x0, top, self.x0 + CARD_W, bottom, 12, CARD)

        risk_top = self.layout["risk"][0]
        self.risk_bar = (self.x0 + 16, risk_top + 52, CARD_W - 32, 12)
        bx, by, bw, bh = (v * s for v in self.risk_bar)
        gradient = HEAT_LUT[np.linspace(0, 255, bw).astype(np.uint8)]
        self.blank[by:by + bh, bx:bx + bw] = gradient[None, :, :]
        bx, by, bw, bh = self.risk_bar

        t = self.text
        t.add("Altamont Bird Monitor", (self.x0, 24), TEXT, 20, "bold")
        t.add("Live camera  ·  automatic turbine slowdown", (self.x0, 50), MUTED, 13)
        t.add("STATUS", (self.x0 + 16, self.layout["status"][0] + 14), MUTED, 11, "medium")
        t.add("COLLISION RISK", (self.x0 + 16, risk_top + 14), MUTED, 11, "medium")
        t.add("low", (bx, by + 18), DIM, 11)
        t.add("high", (bx + bw, by + 18), DIM, 11, anchor="ra")
        t.add(f"risk over the last {HISTORY_S:.0f} s", (bx, risk_top + 114), DIM, 11)
        t.add("WHY THIS DECISION", (self.x0 + 16, self.layout["why"][0] + 14), MUTED, 11, "medium")
        t.add("The turbine slows only when all four are true.", (self.x0 + 16, self.layout["why"][1] - 24), DIM, 12)
        t.add("TURBINE", (self.x0 + 16, self.layout["turbine"][0] + 14), MUTED, 11, "medium")
        t.add("0° catches the wind  ·  90° feathered", (self.x0 + 130, self.layout["turbine"][1] - 20), DIM, 11)
        t.flush(self.blank)

    def draw(self, frame, fps: float, mode: str, monitor, dt: float):
        a = monitor.assessment
        self.rotor_angle = (self.rotor_angle + monitor.turbine.rpm / 60 * 2 * math.pi * dt) % (2 * math.pi)
        if self.history is None:
            self.history = deque(maxlen=max(10, int(HISTORY_S / dt)))
        self.history.append(a["risk"])

        np.copyto(self.canvas, self.blank)
        self.pen.img = self.canvas
        if self.scale == 1:
            self.canvas[:, :config.FRAME_WIDTH] = frame
        else:
            self.canvas[:, :self.video_size[0]] = cv2.resize(frame, self.video_size, interpolation=cv2.INTER_LINEAR)

        self.pill_box = self.status_pill_box(a)
        self.draw_heat_field(a["risk"])
        self.draw_turbine_zone(a)
        self.draw_bird(monitor, a)
        self.draw_status_pill(a)
        self.draw_sidebar(monitor, a, fps, mode)
        self.text.flush(self.canvas)
        return self.canvas

    def draw_heat_field(self, risk: float):
        if self.field_strength is None:
            return
        x1, y1, x2, y2 = self.field_box
        roi = self.canvas[y1:y2, x1:x2]
        weight = self.field_strength * (0.10 + 0.40 * risk)
        blended = cv2.blendLinear(roi, self.field_color, 1 - weight, weight)
        roi[:] = blended

    def draw_turbine_zone(self, a: dict):
        center = config.TURBINE_CENTER
        radius = config.ROTOR_RADIUS_PX
        color = LEVEL_COLOR[DANGER] if a["level"] == DANGER else TEXT
        self.pen.dashed_circle(center, radius, color, 2)
        self.pen.circle(center, 6, color)
        self.pen.circle(center, 10, color, 1)
        self.text.add("blade sweep", (center[0], center[1] - radius - 10), color, 14, "medium", "md")

    def draw_bird(self, monitor, a: dict):
        target, flight = monitor.target, monitor.flight
        color = LEVEL_COLOR[a["level"]]

        trail = list(monitor.path.trail)
        for i in range(1, len(trail)):
            fade = i / len(trail)
            shade_color = tuple(int(d + (t - d) * fade) for d, t in zip(DIM, TEXT))
            self.pen.line(trail[i - 1], trail[i], shade_color, 2)

        if target is None:
            return

        x, y, w, h = target["bbox"]
        arm = int(max(10, min(40, min(w, h) * 0.25)))
        for (px, py), (dx, dy) in [((x, y), (1, 1)), ((x + w, y), (-1, 1)), ((x, y + h), (1, -1)), ((x + w, y + h), (-1, -1))]:
            self.pen.line((px, py), (px + dx * arm, py), color, 3)
            self.pen.line((px, py), (px, py + dy * arm), color, 3)

        label = f"{target['name']}  {target['conf'] * 100:.0f}%"
        if self.chip_hits_pill(label, x, y - 32):
            self.chip(label, (x, y + h + 8), color)
        else:
            self.chip(label, (x, y - 8), color, anchor_bottom=True)

        if flight is None:
            return
        bird_pt = (int(flight["x"]), int(flight["y"]))
        self.pen.circle(bird_pt, 5, color)

        if flight["distance"] <= config.ROTOR_RADIUS_PX:
            return
        if a["impact"] is not None:
            hit = (int(a["impact"][0]), int(a["impact"][1]))
            path_color = heat_color(a["risk"]) if target["protected"] else MUTED
            self.pen.dashed_line(bird_pt, hit, path_color, 3)
            self.pen.line((hit[0] - 10, hit[1] - 10), (hit[0] + 10, hit[1] + 10), path_color, 3)
            self.pen.line((hit[0] - 10, hit[1] + 10), (hit[0] + 10, hit[1] - 10), path_color, 3)
            self.chip(f"reaches blades in {flight['ttc']:.0f} s", (hit[0] + 16, hit[1] - 12), path_color)
        else:
            miss, t = closest_approach(flight["x"], flight["y"], flight["vx"], flight["vy"])
            t = t if 0 < t < 10 else 2.0
            end = (int(flight["x"] + flight["vx"] * t), int(flight["y"] + flight["vy"] * t))
            self.pen.dashed_line(bird_pt, end, MUTED, 2)
            self.pen.circle(end, 7, MUTED, 2)
            if miss > config.ROTOR_RADIUS_PX and math.hypot(flight["vx"], flight["vy"]) > 1:
                self.chip(f"misses blades by {miss - config.ROTOR_RADIUS_PX:.0f} px", (end[0] + 12, end[1] - 12), MUTED)

    def chip(self, text: str, xy, color, anchor_bottom: bool = False):
        size = 14
        w = int(self.text.width(text, size, "medium")) + 16
        h = 24
        x, y = int(xy[0]), int(xy[1]) - (h if anchor_bottom else 0)
        x = max(4, min(config.FRAME_WIDTH - w - 4, x))
        y = max(4, min(config.FRAME_HEIGHT - h - 4, y))
        self.pen.rounded_rect(x, y, x + w, y + h, 8, color)
        self.text.add(text, (x + 8, y + h // 2), BG, size, "medium", "lm")

    def status_pill_box(self, a: dict):
        width = int(max(self.text.width(a["headline"], 24, "bold"), self.text.width(a["detail"], 15))) + 70
        return 16, 16, 16 + width, 92

    def chip_hits_pill(self, text: str, x: int, y: int) -> bool:
        px1, py1, px2, py2 = self.pill_box
        w = int(self.text.width(text, 14, "medium")) + 16
        return x < px2 and x + w > px1 and y < py2 and y + 24 > py1

    def draw_status_pill(self, a: dict):
        color = LEVEL_COLOR[a["level"]]
        x1, y1, x2, y2 = self.pill_box
        self.pen.shade(x1, y1, x2, y2, BG, 0.75)
        self.pen.rect(16, 16, 22, 92, color)
        self.pen.circle((44, 42), 8, color)
        self.text.add(a["headline"], (62, 42), color, 24, "bold", "lm")
        self.text.add(a["detail"], (38, 72), TEXT, 15, anchor="lm")
        if not self.calibrated:
            note = "Turbine position not set: run with --pick-turbine to mark it"
            self.pen.shade(16, config.FRAME_HEIGHT - 40, 32 + int(self.text.width(note, 13)), config.FRAME_HEIGHT - 12, BG, 0.75)
            self.text.add(note, (24, config.FRAME_HEIGHT - 26), TEXT, 13, anchor="lm")

    def draw_sidebar(self, monitor, a: dict, fps: float, mode: str):
        self.draw_status_card(a)
        self.draw_risk_card(a)
        self.draw_why_card(a)
        self.draw_turbine_card(monitor)
        x = self.x0
        self.text.add(f"Slowdowns this session: {monitor.switch.events}", (x, config.FRAME_HEIGHT - 34), MUTED, 13)
        self.text.add(f"{fps:.0f} fps  ·  {mode}  ·  press Q to quit", (x, config.FRAME_HEIGHT - 16), DIM, 11)

    def draw_status_card(self, a: dict):
        top, bottom = self.layout["status"]
        color = LEVEL_COLOR[a["level"]]
        self.pen.rect(self.x0, top + 12, self.x0 + 5, bottom - 12, color)
        self.text.add(a["headline"], (self.x0 + 16, top + 34), color, 24, "bold")
        for i, line in enumerate(self.text.wrap(a["detail"], CARD_W - 32, 14)[:3]):
            self.text.add(line, (self.x0 + 16, top + 70 + i * 19), TEXT, 14)

    def draw_risk_card(self, a: dict):
        top, _ = self.layout["risk"]
        bx, by, bw, bh = self.risk_bar
        risk = a["risk"]
        word = risk_word(risk)
        self.text.add(f"{word}  {risk * 100:.0f}%", (self.x0 + CARD_W - 16, top + 12), heat_color(risk) if risk >= 0.15 else MUTED, 16, "bold", "ra")

        mx = bx + bw * risk
        self.pen.line((mx, by - 6), (mx, by + bh + 3), TEXT, 2)
        self.pen.poly([(mx - 6, by - 12), (mx + 6, by - 12), (mx, by - 4)], TEXT)

        spark_top, spark_h = top + 86, 22
        values = list(self.history)
        if len(values) > 1:
            n = len(values)
            for col in range(bw):
                v = values[int(col * (n - 1) / max(1, bw - 1))]
                if v > 0.01:
                    self.pen.rect(bx + col, spark_top + spark_h - max(1, v * spark_h), bx + col + 1, spark_top + spark_h, heat_color(v))
        self.pen.line((bx, spark_top + spark_h), (bx + bw, spark_top + spark_h), LINE, 1)

    def draw_why_card(self, a: dict):
        top, _ = self.layout["why"]
        x = self.x0 + 16
        if not a["checks"]:
            self.text.add("Waiting for a bird to analyse…", (x, top + 44), DIM, 14)
            return

        for i, check in enumerate(a["checks"]):
            y = top + 48 + i * 30
            if check["passed"]:
                self.pen.circle((x + 8, y), 8, LEVEL_COLOR[DANGER])
                self.pen.line((x + 4, y), (x + 7, y + 3), BG, 2)
                self.pen.line((x + 7, y + 3), (x + 12, y - 3), BG, 2)
                label_color = TEXT
            else:
                self.pen.circle((x + 8, y), 8, DIM, 2)
                label_color = MUTED
            self.text.add(check["label"], (x + 26, y), label_color, 14, "medium", "lm")
            self.text.add(check["value"], (self.x0 + CARD_W - 16, y), MUTED, 13, anchor="rm")

    def draw_turbine_card(self, monitor):
        top, _ = self.layout["turbine"]
        turbine = monitor.turbine
        slowing = monitor.curtailing
        color = LEVEL_COLOR[DANGER] if slowing else LEVEL_COLOR[CLEAR]

        cx, cy, r = self.x0 + 60, top + 66, 34
        self.pen.line((cx, cy), (cx, cy + 52), MUTED, 3)
        for k in range(3):
            angle = self.rotor_angle + k * 2 * math.pi / 3
            tip = (cx + r * math.cos(angle), cy + r * math.sin(angle))
            self.pen.line((cx, cy), tip, color, 5)
        self.pen.circle((cx, cy), 6, TEXT)

        x = self.x0 + 130
        w = CARD_W - 146
        self.text.add("Slowing down" if slowing else "Running normally", (x, top + 30), color, 17, "bold")
        self.text.add("Rotor speed", (x, top + 50), MUTED, 12)
        self.text.add(f"{turbine.rpm:.1f} rpm", (x + w, top + 50), TEXT, 12, "medium", "ra")
        self.pen.bar(x, top + 66, w, 8, turbine.rpm / config.NOMINAL_RPM, color)
        self.text.add("Blade angle", (x, top + 82), MUTED, 12)
        self.text.add(f"{turbine.pitch:.0f}°", (x + w, top + 82), TEXT, 12, "medium", "ra")
        self.pen.bar(x, top + 98, w, 8, turbine.feather_fraction(), color)
