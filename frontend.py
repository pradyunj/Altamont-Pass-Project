import math
from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

# Color palette (matte charcoal SCADA theme)
BG_DARK = "#14181E"
CARD_BG = "#1A2029"
BORDER = "#2A323D"
TEXT_MAIN = "#E6EDF3"
TEXT_DIM = "#8B949E"
GREEN = "#22C55E"
GREEN_BG = "#132A1C"
AMBER = "#F59E0B"
AMBER_BG = "#281F10"
RED = "#EF4444"
RED_BG = "#2D1517"

# Warm ridge heatmap stops (transparent-dark -> amber -> orange-red)
HEAT_STOPS = ["#000000", "#451A03", "#B45309", "#F59E0B", "#FB923C", "#EF4444"]


@lru_cache(None)
def get_font(size, style="regular"):
    candidates = {
        "regular": ["SFNS.ttf", "Helvetica.ttc", "Arial.ttf", "DejaVuSans.ttf"],
        "bold": ["HelveticaNeue.ttc", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"],
        "mono": ["Menlo.ttc", "SFNSMono.ttf", "DejaVuSansMono.ttf", "Courier New.ttf"],
    }
    for name in candidates[style]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def make_heat_palette():
    stops = np.array([list(bytes.fromhex(c[1:])) for c in HEAT_STOPS])
    lut = np.stack(
        [np.interp(np.linspace(0, len(col) - 1, 256), np.arange(len(col)), col) for col in stops.T],
        axis=1,
    )
    return lut.astype(np.uint8)


def heading_text(vx, vy):
    """Image angle measured clockwise from up. No world orientation is assumed."""
    if abs(vx) < 1e-2 and abs(vy) < 1e-2:
        return "---"
    deg = (math.degrees(math.atan2(vy, vx)) + 90) % 360
    return f"{round(deg) % 360:03d}°"


def draw_bird_icon(draw, x, y, span, color, scale):
    wing = [
        (0, -10), (2, -9), (3, -4), (12, -6), (21, -14), (34, -17), (50, -24),
        (45, -18), (37, -14), (50, -17), (46, -13), (35, -9), (47, -11),
        (43, -7), (33, -4), (42, -5), (34, 0), (23, 3), (14, 3), (5, 6),
        (3, 11), (7, 17), (0, 19),
    ]
    pts = wing + [(-u, v) for u, v in wing[-2:0:-1]]
    poly = [((x + u * span / 100) * scale, (y + v * span / 100) * scale) for u, v in pts]
    draw.polygon(poly, fill=color)


def draw_turbine_blades(draw, cx, cy, radius, angle, scale, fill="#D8E0E8", outline="#94A3B8"):
    for k in range(3):
        a = angle + k * (2 * math.pi / 3)
        ca, sa = math.cos(a), math.sin(a)
        nx, ny = -sa, ca
        pts = [
            (cx + nx * radius * 0.035, cy + ny * radius * 0.035),
            (cx + ca * radius * 0.25 + nx * radius * 0.045, cy + sa * radius * 0.25 + ny * radius * 0.045),
            (cx + ca * radius, cy + sa * radius),
            (cx + ca * radius * 0.25 - nx * radius * 0.025, cy + sa * radius * 0.25 - ny * radius * 0.025),
            (cx - nx * radius * 0.035, cy - ny * radius * 0.035),
        ]
        draw.polygon([(px * scale, py * scale) for px, py in pts], fill=fill, outline=outline)
    hub_r = max(3, radius * 0.07)
    draw.ellipse(
        ((cx - hub_r) * scale, (cy - hub_r) * scale, (cx + hub_r) * scale, (cy + hub_r) * scale),
        fill=fill,
        outline=outline,
        width=max(1, scale),
    )


@lru_cache(maxsize=1)
def build_altamont_hills(w=1180, h=900):
    """Daylight Altamont Pass sky and golden California rolling hills for demo mode."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    y_norm = np.linspace(0.0, 1.0, h)[:, None]

    # Soft blue California sky fading to warm hazy horizon
    top_rgb = np.array([118, 166, 208], dtype=np.float32)
    mid_rgb = np.array([186, 210, 226], dtype=np.float32)
    bot_rgb = np.array([224, 216, 198], dtype=np.float32)

    sky = np.where(
        y_norm < 0.55,
        top_rgb + (mid_rgb - top_rgb) * (y_norm / 0.55),
        mid_rgb + (bot_rgb - mid_rgb) * ((y_norm - 0.55) / 0.45),
    )
    img[:] = np.clip(sky[:, None, :], 0, 255).astype(np.uint8)

    xs = np.arange(w, dtype=np.float32)
    layers = [
        (0.67, 36, 0.0045, 0.6, (158, 150, 134)),
        (0.73, 44, 0.0055, 2.1, (166, 144, 110)),
        (0.80, 38, 0.0068, 4.0, (176, 146, 98)),
        (0.87, 30, 0.0085, 1.3, (154, 124, 78)),
    ]
    for base_y, amp, freq, phase, color in layers:
        ridge = (
            h * base_y
            + amp * np.sin(xs * freq + phase)
            + (amp * 0.4) * np.cos(xs * freq * 2.3 - phase)
            + (amp * 0.15) * np.sin(xs * freq * 5.1 + phase)
        )
        poly = np.vstack([
            np.column_stack([xs, ridge]),
            [[w - 1, h - 1], [0, h - 1]],
        ]).astype(np.int32)
        cv2.fillPoly(img, [poly], color)
        # Subtle ridge highlight
        cv2.polylines(img, [np.column_stack([xs, ridge]).astype(np.int32)], False, (196, 174, 132), 1, cv2.LINE_AA)

    return img


class Dashboard:
    width, height = 1600, 900
    view_w = 1180
    side_w = 420

    def __init__(self, calibrated=False, scale=1, *, live=False):
        self.calibrated = calibrated
        self.live = live
        self.scale = max(1, min(2, scale))
        # Analysis coordinates and display supersampling are separate transforms.
        self.fit = min(self.view_w / config.FRAME_WIDTH, self.height / config.FRAME_HEIGHT)
        self.image_w = round(config.FRAME_WIDTH * self.fit)
        self.image_h = round(config.FRAME_HEIGHT * self.fit)
        self.left = (self.view_w - self.image_w) // 2
        self.top = (self.height - self.image_h) // 2
        self.heat = np.zeros((180, 320), np.float32)
        self.heat_lut = make_heat_palette()
        self.layer = 0  # 0 = Overlay, 1 = Terrain, 2 = Camera
        self.angle = -1.2
        self.history = deque(maxlen=120)

    def key(self, key):
        if key == ord("h"):
            self.layer = (self.layer + 1) % 3
        elif key == ord("r"):
            self.heat.fill(0)

    def observe(self, visible, dt):
        self.heat *= math.exp(-dt / 12.0)
        rows, cols = self.heat.shape
        for bird, flight in visible.values():
            if bird["confirmed"]:
                gx = math.floor(flight["x"] * cols / config.FRAME_WIDTH)
                gy = math.floor(flight["y"] * rows / config.FRAME_HEIGHT)
                if 0 <= gx < cols and 0 <= gy < rows:
                    self.heat[gy, gx] += min(dt, 0.25)

    def _build_viewport_rgb(self, frame):
        size = (self.image_w, self.image_h)
        region = np.s_[self.top:self.top + self.image_h, self.left:self.left + self.image_w]
        if self.layer == 1:
            base = build_altamont_hills(self.view_w, self.height).copy()
        else:
            base = cv2.copyMakeBorder(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB),
                                      self.top, self.height - self.image_h - self.top,
                                      self.left, self.view_w - self.image_w - self.left,
                                      cv2.BORDER_CONSTANT, value=tuple(bytes.fromhex(BG_DARK[1:])))

        if self.layer == 2:
            return base

        density = cv2.GaussianBlur(self.heat, (0, 0), 5)
        peak = float(density.max())
        if peak > 1e-4:
            norm = np.sqrt(density / peak)
            idx = cv2.resize((norm * 255).astype(np.uint8), size)
            alpha = cv2.resize(norm * 0.58, size)[:, :, None]
            heat_rgb = self.heat_lut[idx].astype(np.float32)
            base[region] = np.clip(base[region] * (1.0 - alpha) + heat_rgb * alpha, 0, 255)
        return base

    def _to_view(self, x, y):
        return self.left + x * self.fit, self.top + y * self.fit

    def _bracket_box(self, bbox):
        """Enlarge small markers about the measured center, preserving its location."""
        x, y, w, h = bbox
        cx, cy = self._to_view(x + w / 2, y + h / 2)
        w, h = max(36, w * self.fit), max(36, h * self.fit)
        return cx - w / 2, cy - h / 2, w, h

    def _draw_reticle(self, draw, cx, cy, r, color, scale):
        s = scale
        # Outer and inner technical rings
        draw.ellipse(((cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s), outline=color, width=max(1, s))
        ir = r * 0.58
        draw.ellipse(((cx - ir) * s, (cy - ir) * s, (cx + ir) * s, (cy + ir) * s), outline=color, width=max(1, s))

        # Radial degree tick marks around the swept zone
        for deg in range(0, 360, 5 if r >= 50 else 30):
            rad = math.radians(deg)
            if deg % 90 == 0:
                t_in, t_out = r - min(18, r * 0.3), r + min(14, r * 0.25)
            elif deg % 30 == 0:
                t_in, t_out = r - min(12, r * 0.2), r + min(4, r * 0.1)
            else:
                t_in, t_out = r - 6, r
            x1, y1 = cx + math.cos(rad) * t_in, cy + math.sin(rad) * t_in
            x2, y2 = cx + math.cos(rad) * t_out, cy + math.sin(rad) * t_out
            draw.line([(x1 * s, y1 * s), (x2 * s, y2 * s)], fill=color, width=max(1, s))

    def _draw_brackets(self, draw, x, y, w, h, color, scale):
        s = scale
        arm = max(10, min(22, int(min(w, h) * 0.3)))
        lw = max(2, 2 * s)
        x1, y1, x2, y2 = x, y, x + w, y + h
        corners = [
            [(x1, y1 + arm), (x1, y1), (x1 + arm, y1)],
            [(x2 - arm, y1), (x2, y1), (x2, y1 + arm)],
            [(x1, y2 - arm), (x1, y2), (x1 + arm, y2)],
            [(x2 - arm, y2), (x2, y2), (x2, y2 - arm)],
        ]
        for pts in corners:
            draw.line([(px * s, py * s) for px, py in pts], fill=color, width=lw)

    def _draw_demo_turbine(self, draw, cx, cy, r, scale):
        s = scale
        # Tapered white tower anchored into the ridge
        base_y = self.height - 72
        tower = [
            ((cx - 8) * s, cy * s),
            ((cx + 8) * s, cy * s),
            ((cx + 15) * s, base_y * s),
            ((cx - 15) * s, base_y * s),
        ]
        draw.polygon(tower, fill="#E2E8F0", outline="#94A3B8")
        # Small concrete pad at the base
        draw.rectangle(
            ((cx - 22) * s, (base_y - 4) * s, (cx + 22) * s, (base_y + 4) * s),
            fill="#94A3B8",
            outline="#64748B",
        )
        draw_turbine_blades(draw, cx, cy, r, self.angle, s, fill="#F8FAFC", outline="#94A3B8")

    def draw(self, frame, fps, mode, monitor, dt):
        self.observe(monitor.visible, dt)
        self.history.append(monitor.turbine.rpm)
        self.angle += (monitor.turbine.rpm / 60.0) * 2.0 * math.pi * dt

        s = self.scale
        canvas = Image.new("RGB", (self.width * s, self.height * s), BG_DARK)

        # Clip graphics at the viewport edge, including off-center rotor disks.
        view_rgb = self._build_viewport_rgb(frame)
        view_img = Image.fromarray(view_rgb).resize((self.view_w * s, self.height * s), Image.BILINEAR)
        pen = ImageDraw.Draw(view_img, "RGBA")

        def txt(x, y, val, size, color=TEXT_MAIN, style="regular", anchor="lm"):
            pen.text((x * s, y * s), str(val), fill=color, font=get_font(size * s, style), anchor=anchor)

        def rbox(x, y, w, h, fill, outline=None, radius=8, width=1):
            pen.rounded_rectangle(
                (x * s, y * s, (x + w) * s, (y + h) * s),
                radius=radius * s,
                fill=fill,
                outline=outline,
                width=max(1, width * s) if outline else 0,
            )

        # Turbine reticle (+ simulated turbine in terrain view)
        tcx, tcy = self._to_view(*config.TURBINE_CENTER)
        tr = config.ROTOR_RADIUS_PX * self.fit
        if self.layer == 1:
            self._draw_demo_turbine(pen, tcx, tcy, tr, s)

        reticle_color = RED if monitor.threat_ids else (AMBER if monitor.curtailing else "#8297B6D0")
        self._draw_reticle(pen, tcx, tcy, tr, reticle_color, s)

        # Only project as far as the first 2D entry or five seconds, whichever comes first.
        right, bottom = self.left + self.image_w, self.top + self.image_h
        demo = mode.startswith("DEMO")
        path_shown = False
        for tid, (bird, flight) in monitor.visible.items():
            selected = bird is monitor.target
            accent = AMBER if selected else "#E6EDF3"

            trail = [self._to_view(*p) for p in monitor.paths[tid].trail]
            if len(trail) > 1:
                pen.line([(px * s, py * s) for px, py in trail], fill=accent, width=max(2, 2 * s))

            bx, by = self._to_view(flight["x"], flight["y"])
            if not (self.left <= bx < right and self.top <= by < bottom):
                continue

            if selected and self.layer != 2 and flight["ttc"] > 0 and (flight.get("vx") or flight.get("vy")):
                horizon = min(5.0, flight["ttc"])
                dx = flight.get("vx", 0.0) * horizon * self.fit
                dy = flight.get("vy", 0.0) * horizon * self.fit
                for step in range(1, 15):
                    u = step / 14.0
                    px, py = bx + dx * u, by + dy * u
                    if self.left + 3 < px < right - 3 and self.top + 3 < py < bottom - 3:
                        path_shown = True
                        pen.ellipse(((px - 2.5) * s, (py - 2.5) * s, (px + 2.5) * s, (py + 2.5) * s), fill=AMBER)

            # Bird icon in terrain mode, corner brackets on all modes
            if self.layer == 1:
                draw_bird_icon(pen, bx, by, 58 if selected else 38, "#1E1B18", s)

            bbox = bird.get("bbox")
            if bbox:
                rx, ry, rw, rh = self._bracket_box(bbox)
            else:
                half = 34 if selected else 24
                rx, ry, rw, rh = bx - half, by - half, half * 2, half * 2
            self._draw_brackets(pen, rx, ry, rw, rh, accent, s)
            tag_y = ry - 32 if ry >= self.top + 36 else ry + rh + 8
            tag_y = max(self.top + 4, min(tag_y, bottom - 28))

            if selected:
                conf_txt = f"  SCORE {bird['conf']:.2f}" if not demo else ""
                label = f"TRK-{tid:02d}  {bird['name'].upper()}{conf_txt}"
                tw = int(get_font(13 * s, "mono").getlength(label) / s) + 18
                tag_x = max(self.left + 4, min(rx, right - tw - 4))
                rbox(tag_x, tag_y, tw, 24, AMBER, radius=4)
                txt(tag_x + 9, tag_y + 12, label, 13, "#111418", "mono")
            else:
                label = f"TRK-{tid:02d}"
                tw = int(get_font(12 * s, "mono").getlength(label) / s) + 14
                tag_x = max(self.left + 4, min(rx, right - tw - 4))
                rbox(tag_x, tag_y, tw, 22, "#14181ED8", BORDER, radius=4)
                txt(tag_x + 7, tag_y + 11, label, 12, TEXT_MAIN, "mono")

        if self.layer == 1:
            canvas.paste(view_img, (0, 0))
        else:
            bounds = (self.left * s, self.top * s, right * s, bottom * s)
            canvas.paste(view_img.crop(bounds), bounds)
        pen = ImageDraw.Draw(canvas, "RGBA")

        # Distinguish source and loop rate from the simulated rotor response.
        feed_tag = "SYNTHETIC DEMO" if demo else ("LIVE CAMERA" if self.live else "VIDEO FILE")
        rate = f"{fps:.0f} FPS" if fps > 0 else "STARTING"
        pill_text = f"{feed_tag}  •  {'SIM' if demo else 'LOOP'} {rate}"
        pw = int(get_font(13 * s, "mono").getlength(pill_text) / s) + 40
        rbox(18, 18, pw, 32, "#14181EE0", BORDER, radius=6)
        pen.ellipse((30 * s, 30 * s, 38 * s, 38 * s), fill=GREEN)
        txt(46, 34, pill_text, 13, TEXT_MAIN, "mono")

        layer_name = ("OVERLAY", "TERRAIN", "CAMERA")[self.layer]
        zone_name = "MARKED 2D" if self.calibrated else "VIRTUAL 2D"
        rbox(18, self.height - 52, 220, 34, "#14181ED8", BORDER, radius=6)
        txt(30, self.height - 35, f"{layer_name}  •  {zone_name}", 12, TEXT_MAIN, "mono")

        summary = f"TRACKS {len(monitor.visible)}"
        if path_shown:
            summary += "  •  PATH UP TO 5 s"
        pw = int(get_font(12 * s, "mono").getlength(summary) / s) + 32
        rbox(self.view_w - 18 - pw, self.height - 52, pw, 34, "#14181ED8", BORDER, radius=6)
        txt(self.view_w - 18 - pw / 2, self.height - 35, summary, 12, TEXT_MAIN, "mono", "mm")

        # Sidebar separator
        sx = self.view_w
        pen.line([(sx * s, 0), (sx * s, self.height * s)], fill=BORDER, width=max(1, s))

        # 1. Sidebar Header
        txt(sx + 24, 38, "ALTAMONT PASS", 22, TEXT_MAIN, "bold")
        txt(sx + 24, 62, "ROTOR SIMULATION", 12, TEXT_DIM, "mono")

        if monitor.threat_ids:
            st_label, st_col, st_bg = "SLOWING", RED, RED_BG
        elif monitor.curtailing:
            st_label, st_col, st_bg = "HOLDING", AMBER, AMBER_BG
        else:
            st_label, st_col, st_bg = "WATCHING", GREEN, GREEN_BG

        rbox(self.width - 134, 28, 110, 30, st_bg, st_col, radius=15)
        pen.ellipse(((self.width - 120) * s, 39 * s, (self.width - 112) * s, 47 * s), fill=st_col)
        txt(self.width - 104, 43, st_label, 12, st_col, "mono")
        pen.line([((sx + 24) * s, 84 * s), ((self.width - 24) * s, 84 * s)], fill=BORDER, width=max(1, s))

        # 2. Simulated rotor and speed gauge
        rbox(sx + 24, 102, self.side_w - 48, 306, CARD_BG, BORDER, radius=10)
        dial_cx, dial_cy, dial_r = sx + self.side_w // 2, 218, 86
        pen.ellipse(
            ((dial_cx - dial_r) * s, (dial_cy - dial_r) * s, (dial_cx + dial_r) * s, (dial_cy + dial_r) * s),
            outline="#334155",
            width=max(1, s),
        )
        for deg in range(0, 360, 10):
            rad = math.radians(deg)
            tin = dial_r - (9 if deg % 30 == 0 else 4)
            pen.line(
                [((dial_cx + math.cos(rad) * tin) * s, (dial_cy + math.sin(rad) * tin) * s),
                 ((dial_cx + math.cos(rad) * dial_r) * s, (dial_cy + math.sin(rad) * dial_r) * s)],
                fill="#475569",
                width=max(1, s),
            )
        blade_tint = AMBER if monitor.curtailing else "#CBD5E1"
        draw_turbine_blades(pen, dial_cx, dial_cy, dial_r * 0.78, self.angle, s, fill="#1E293B", outline=blade_tint)
        rbox(dial_cx - 58, dial_cy + 14, 116, 28, "#14181EE6", BORDER, radius=6)
        txt(dial_cx, dial_cy + 28, f"{monitor.turbine.rpm:.1f} RPM", 15, TEXT_MAIN, "mono", "mm")

        # Segmented blade pitch gauge
        txt(sx + 40, 336, "SIMULATED SPEED", 12, TEXT_DIM, "mono")
        txt(self.width - 40, 336, f"PITCH {monitor.turbine.pitch:.1f}°", 12, TEXT_MAIN, "mono", "rm")

        segs = 24
        bar_x, bar_y, bar_w, bar_h = sx + 40, 356, self.side_w - 80, 14
        seg_w = (bar_w - (segs - 1) * 3) / segs
        rpm_ratio = max(0.0, min(1.0, monitor.turbine.rpm / max(1.0, config.NOMINAL_RPM)))
        lit = int(round(rpm_ratio * segs))
        for i in range(segs):
            x0 = bar_x + i * (seg_w + 3)
            if i < lit:
                col = RED if monitor.threat_ids else (AMBER if monitor.curtailing else GREEN)
            else:
                col = "#242C37"
            pen.rectangle((x0 * s, bar_y * s, (x0 + seg_w) * s, (bar_y + bar_h) * s), fill=col)

        txt(sx + 40, 388, f"0 RPM", 11, TEXT_DIM, "mono")
        txt(self.width - 40, 388, f"{config.NOMINAL_RPM:.0f} RPM MAX", 11, TEXT_DIM, "mono", "rm")

        # 3. Active Track Card
        target = monitor.target
        flight = monitor.flight if target else None
        card_fill = AMBER_BG if target else CARD_BG
        card_border = AMBER if target else BORDER
        rbox(sx + 24, 426, self.side_w - 48, 212, card_fill, card_border, radius=10)
        if target:
            pen.rounded_rectangle(
                ((sx + 24) * s, 426 * s, (sx + 30) * s, 638 * s),
                radius=3 * s,
                fill=AMBER,
            )

        track_id = next((n for n, (b, _) in monitor.visible.items() if b is target), None)
        samples = len(monitor.paths[track_id].trail) if track_id is not None else 0
        t_header = f"TRACK #{track_id:02d} — {target['name'].upper()}" if target else "NO ACTIVE TARGET"
        txt(sx + 44, 452, t_header, 13, TEXT_MAIN if target else TEXT_DIM, "mono")

        if flight and math.isfinite(flight["ttc"]):
            ttc_str = f"{flight['ttc']:.1f} s" if flight["ttc"] > 0 else "INSIDE DISK"
            ttc_col = RED if flight["ttc"] <= config.TTC_CRITICAL_S else AMBER
        elif target and samples < 2:
            ttc_str, ttc_col = "MEASURING", TEXT_DIM
        elif target:
            ttc_str, ttc_col = "NO 2D ENTRY", TEXT_MAIN
        else:
            ttc_str, ttc_col = "SCANNING", TEXT_DIM

        txt(sx + 44, 492, ttc_str, 28, ttc_col, "bold")
        txt(sx + 44, 518, "PROJECTED DISK ENTRY  /  IMAGE PLANE", 11, TEXT_DIM, "mono")
        pen.line([((sx + 44) * s, 536 * s), ((self.width - 40) * s, 536 * s)], fill=BORDER, width=max(1, s))

        speed = math.hypot(flight.get("vx", 0), flight.get("vy", 0)) if flight else 0.0
        head = heading_text(flight.get("vx", 0), flight.get("vy", 0)) if flight else "---"
        tort = flight.get("tortuosity", 1.0) if flight else 0.0
        path_lbl = "---"
        if samples >= config.TORTUOSITY_MIN_POINTS and speed >= .01:
            path_lbl = "DIRECT" if tort >= config.TORTUOSITY_THRESHOLD else "CURVED"
        conf_lbl = (f"{target['conf']:.0%}" if not demo else "DEMO") if target else "---"

        txt(sx + 44, 560, "SPEED:", 12, TEXT_DIM, "mono")
        txt(sx + 104, 560, f"{speed:.0f} px/s" if flight else "---", 12, TEXT_MAIN, "mono")
        txt(sx + 216, 560, "ANGLE (0° UP)", 12, TEXT_DIM, "mono")
        txt(self.width - 40, 560, head, 12, TEXT_MAIN, "mono", "rm")

        txt(sx + 44, 594, "FLIGHT:", 12, TEXT_DIM, "mono")
        txt(sx + 104, 594, path_lbl, 12, TEXT_MAIN, "mono")
        txt(sx + 216, 594, "SCORE:", 12, TEXT_DIM, "mono")
        txt(self.width - 40, 594, conf_lbl, 12, TEXT_MAIN, "mono", "rm")

        # 4. Automated Response Card + RPM Sparkline
        rbox(sx + 24, 656, self.side_w - 48, 174, CARD_BG, BORDER, radius=10)
        txt(sx + 40, 680, "SIMULATED RESPONSE", 12, TEXT_DIM, "mono")
        pitch_state = "FEATHERING" if monitor.threat_ids else ("HOLDING" if monitor.curtailing else "STANDBY")
        triggers = ", ".join(f"#{i}" for i in monitor.threat_ids[:4]) or "NONE"
        rows = [
            ("BLADE PITCH", pitch_state, AMBER if monitor.curtailing else TEXT_MAIN),
            ("SLOWDOWNS", str(monitor.switch.events), TEXT_MAIN),
            ("TRIGGERS", triggers, RED if monitor.threat_ids else TEXT_DIM),
        ]
        for idx_r, (k, v, col) in enumerate(rows):
            ry = 708 + idx_r * 24
            txt(sx + 40, ry, f"{k}:", 12, TEXT_DIM, "mono")
            txt(self.width - 40, ry, v, 12, col, "mono", "rm")

        # Compact RPM history trace at bottom of card
        if len(self.history) > 1:
            gx0, gx1, gy_bot, gh = sx + 40, self.width - 40, 816, 34
            pen.line([(gx0 * s, gy_bot * s), (gx1 * s, gy_bot * s)], fill=BORDER, width=max(1, s))
            span_x = gx1 - gx0
            pts = [
                (gx1 - span_x * (i / 119.0), gy_bot - gh * max(0.0, min(1.0, val / max(1.0, config.NOMINAL_RPM))))
                for i, val in enumerate(reversed(self.history))
            ]
            pen.line([(px * s, py * s) for px, py in pts], fill=AMBER if monitor.curtailing else GREEN, width=max(2, 2 * s))

        # 5. Bottom keyboard shortcuts bar
        pen.line([((sx + 24) * s, 848 * s), ((self.width - 24) * s, 848 * s)], fill=BORDER, width=max(1, s))
        shortcuts = [("H", "View", 76), ("Space", "Pause", 112), ("R", "Clear", 82), ("Q", "Quit", 68)]
        cur_x = sx + 24
        for key_lbl, action, slot_w in shortcuts:
            kw = 48 if key_lbl == "Space" else 22
            rbox(cur_x, 861, kw, 22, "#222A35", BORDER, radius=4)
            txt(cur_x + kw / 2, 872, key_lbl, 11, TEXT_MAIN, "mono", "mm")
            txt(cur_x + kw + 7, 872, action, 11, TEXT_DIM, "regular")
            cur_x += slot_w + 10

        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def delivered_results(result):
    """Yield the latest completed observation at each original frame time.

    Hide stale boxes when their forecast horizon expires, even if no newer
    sample is available. An empty detection replaces the previous result.
    """
    pending = iter(result["timeline"])
    row, following = None, next(pending, None)
    for frame in range(result["frames"]):
        while following is not None and following["lag_ms"] <= 1000*(frame-following["frame"])/result["fps"]:
            row, following = following, next(pending, None)
        if row is not None and frame-row["frame"] >= result["forecast_frames"]:
            row = None
        yield row


def replay_panel(image, result, index, row, history):
    """Compose a recorded view. All geometry is relative to the source image."""
    dark, panel, line = "#0C141D", "#14212C", "#2D4051"
    white, low, aqua, gold = "#EDF4F8", "#AEC1D0", "#70E9DC", "#FFCE70"
    canvas = Image.new("RGB", (1600, 900), dark)
    pen = ImageDraw.Draw(canvas)

    def txt(x, y, label, size=19, color=white, style="regular", anchor="lm"):
        pen.text((x, y), label, font=get_font(size, style), fill=color, anchor=anchor)

    draw_bird_icon(pen, 64, 57, 63, aqua, 1)
    txt(112, 52, "Altamont Pass", 35, white, "bold")
    txt(390, 54, "Flight replay", 27, low)
    txt(1568, 54, "OFFLINE   /   IMAGE PLANE", 19, aqua, "mono", "rm")

    h, w = image.shape[:2]
    scale = min(1216/w, 684/h)
    width, height = round(w*scale), round(h*scale)
    view = Image.fromarray(cv2.cvtColor(cv2.resize(image, (width, height)), cv2.COLOR_BGR2RGB))
    ink = ImageDraw.Draw(view)
    tracks = row["tracks"] if row else []
    for track in tracks:
        key = track["id"]
        x, y, bw, bh = [v*scale for v in track["xywh"]]
        cx, cy = x+bw/2, y+bh/2
        trail = history.setdefault(key, deque(maxlen=24))
        if not trail or trail[-1][0] != row["frame"]:
            trail.append((row["frame"], (cx, cy)))
        if len(trail) > 1:
            points = [p for _, p in trail]
            ink.line(points, dark, 5)
            ink.line(points, aqua, 2)
        length = max(4, min(28, bw/3, bh/3))
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            u, v = x+dx*bw, y+dy*bh
            corner = [(u+length*(1-2*dx), v), (u, v), (u, v+length*(1-2*dy))]
            ink.line(corner, dark, 6)
            ink.line(corner, aqua, 3)
        if len(tracks) > 1:
            ink.text((max(1, x), max(1, y-24)), f"#{key}", font=get_font(17, "mono"),
                     fill=aqua, stroke_width=2, stroke_fill=dark, anchor="lt")
        ink.ellipse((cx-5, cy-5, cx+5, cy+5), aqua, dark, 2)
        if "forecast_xy" in track:
            u, v = [z*scale for z in track["forecast_xy"]]
            ink.line([(cx, cy), (u, v)], dark, 4)
            ink.line([(cx, cy), (u, v)], gold, 2)
            ink.ellipse((u-10, v-10, u+10, v+10), outline=dark, width=5)
            ink.ellipse((u-9, v-9, u+9, v+9), outline=gold, width=3)
    canvas.paste(view, (32+(1216-width)//2, 108+(684-height)//2))

    pen.rounded_rectangle((1272, 108, 1568, 792), 16, fill=panel)
    txt(1298, 151, "TRACKER", 18, aqua, "mono")
    focus = max(tracks, key=lambda t: t["confidence"], default=None)
    txt(1298, 205, f'Bird  #{focus["id"]}' if focus else "No active track", 30, white, "bold")
    txt(1298, 247, f'{len(tracks)} in view' if row else "Awaiting fresh result", 18, low)
    pen.line((1298, 283, 1542, 283), line, 2)
    lead = None
    if focus and "forecast_xy" in focus:
        lead = 1000*(row["frame"]+result["forecast_frames"]-index)/result["fps"]
    fields = [
        ("Detector score", f'{focus["confidence"]:.2f}' if focus else "—"),
        ("Source frame", str(row["frame"]) if row else "—"),
        ("Processing lag", f'{row["lag_ms"]:.1f} ms' if row else "—"),
        ("Time to target frame", f"{lead:.0f} ms" if lead is not None else "—"),
    ]
    for n, (label, value) in enumerate(fields):
        txt(1298, 326+103*n, label, 18, low)
        txt(1298, 368+103*n, value, 29, gold if n == 3 else white, "mono")
    pen.line((1298, 710, 1542, 710), line, 2)
    txt(1298, 751, f'{result["policy"].upper()}  /  {result["size"]} PX', 18, low, "mono")
    pen.rectangle((32, 816, 1568, 820), line)
    pen.rectangle((32, 816, 32+1536*(index+1)/result["frames"], 820), aqua)
    txt(32, 858, f'{index/result["fps"]:05.2f} s   /   {result["frames"]/result["fps"]:05.2f} s', 19, white, "mono")
    txt(407, 858, "Last measured center", 20, aqua)
    txt(692, 858, f'Projected center  +{result["forecast_frames"]} frames', 20, gold)
    txt(1568, 858, f'FRAME  {index:04d}', 19, low, "mono", "rm")
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def render_paced(video, result, destination):
    """Write a silent, constant-rate replay after timing. Never replace a file."""
    import os
    from tempfile import TemporaryDirectory

    if destination.suffix.lower() != ".mp4" or destination.exists():
        raise ValueError("Choose a new .mp4 file")
    with TemporaryDirectory(dir=destination.parent) as folder:
        temp = os.path.join(folder, "replay.mp4")
        writer = cv2.VideoWriter()
        cap = cv2.VideoCapture(str(video.resolve()))
        try:
            for codec in ("avc1", "mp4v"):
                if writer.open(temp, cv2.VideoWriter_fourcc(*codec), result["fps"], (1600, 900)):
                    break
            else:
                raise OSError("No MP4 encoder available")
            history = {}
            for index, row in enumerate(delivered_results(result)):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (result["height"], result["width"]):
                    raise ValueError(f"Unexpected source frame {index}")
                writer.write(replay_panel(image, result, index, row, history))
        finally:
            cap.release()
            writer.release()
        check = cv2.VideoCapture(temp)
        try:
            if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != result["frames"] or not check.read()[0]:
                raise OSError("Incomplete MP4 export")
        finally:
            check.release()
        os.link(temp, destination)
