"""Camera-space activity map. Color measures recent occupancy, not danger."""
import math
from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config

INK, PANEL, WHITE, DIM, LINE, GOLD = (
    "#030608", "#091216", "#e9f6fa", "#96b2bc", "#1d343c", "#ffbb5d"
)
COLORS = ["#04121c", "#066681", "#12d2d1", "#f6d057", "#ff833e", "#ff5132"]


@lru_cache(None)
def font(size, style):
    names = {
        "regular": ["IBMPlexSans_400Regular.ttf", "IBMPlexSans-Regular.ttf", "Arial.ttf", "DejaVuSans.ttf"],
        "bold": ["IBMPlexSans_700Bold.ttf", "IBMPlexSans-Bold.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"],
        "mono": ["IBMPlexMono-Regular.ttf", "Menlo.ttc", "consola.ttf", "DejaVuSansMono.ttf"],
    }
    for name in names[style]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def palette():
    stops = np.array([list(bytes.fromhex(c[1:])) for c in COLORS])
    return np.stack([np.interp(np.linspace(0, len(row)-1, 256), np.arange(len(row)), row)
                     for row in stops.T], axis=1).astype(np.uint8)


# A spread-wing silhouette, facing up. Draw in display pixels, not camera pixels.
def raptor(pen, x, y, span, color, scale, outline=None):
    wing = [(0,-10),(2,-9),(3,-4),(12,-6),(21,-14),(34,-17),(50,-24),
            (45,-18),(37,-14),(50,-17),(46,-13),(35,-9),(47,-11),
            (43,-7),(33,-4),(42,-5),(34,0),(23,3),(14,3),(5,6),(3,11),(7,17),(0,19)]
    shape = wing + [(-u,v) for u,v in wing[-2:0:-1]]
    pen.polygon([((x+u*span/100)*scale, (y+v*span/100)*scale) for u,v in shape],
                color, outline, width=scale)


@lru_cache(maxsize=1)
def terrain():
    """Project a synthetic height field back to front, with hidden lines removed."""
    image = np.zeros((648, 1152, 3), np.uint8)
    y, x = np.ogrid[:648, :1152]
    haze = np.exp(-((y-366)/135)**2 - ((x-580)/700)**2)
    image[:] = [3, 8, 12] + haze[:, :, None]*[6, 27, 34]
    for j in range(24, 648, 32):
        image[j, 16::32] = (35, 59, 66)
    u = np.linspace(-1.8, 1.8, 441)
    last = None
    for i in range(139):
        depth = i/138
        z = 1/(1.85-depth)
        X = 576 + 630*u*z
        hill = (82*np.sin(5*u+depth*10) + 38*np.cos(10*u-depth*11) +
                15*np.sin(19*u+depth*18) + 7*np.sin(42*u-depth*22))
        ridge = 95*np.cos(12*depth+u*3) + hill + 130*np.abs(u)
        Y = 308 + 438*depth**1.8 - ridge*z*.86
        row = np.rint(np.column_stack((X,Y))).astype(np.int32)
        if last is not None:
            shade = int(8 + 16*(1-depth))
            cv2.fillPoly(image, [np.vstack((row, last[::-1]))], (3, shade, shade+6))
            if i % 2 == 0:
                tint = (26, 104, 119) if i % 10 == 0 else (12, 54, 69)
                cv2.polylines(image, [row], False, tint, 1, cv2.LINE_AA)
            for a,b in zip(last[::5],row[::5]):
                cv2.line(image, a, b, (12, 51, 62), 1, cv2.LINE_AA)
        last = row
    return image


class Dashboard:
    width, height = 1600, 900

    def __init__(self, calibrated=False, scale=1):
        self.calibrated = calibrated
        self.scale = max(1, min(2, scale))
        self.heat = np.zeros((180, 320), np.float32)
        self.colors = palette()
        intensity = np.minimum(np.arange(256), 200)[:, None] / 255
        self.glow = (self.colors * intensity).astype(np.uint8)
        self.legend = Image.fromarray(self.colors[None, :, :]).resize((256*self.scale, 10*self.scale))
        self.layer = 0
        self.angle = -1.3
        self.elapsed = 0
        self.history = deque(maxlen=120)

    def key(self, key):
        if key == ord("h"):
            self.layer = (self.layer + 1) % 3
        if key == ord("r"):
            self.heat.fill(0)

    def observe(self, visible, dt):
        self.heat *= math.exp(-dt / 12)
        for bird, flight in visible.values():
            if bird["confirmed"]:
                x, y = int(flight["x"] // 4), int(flight["y"] // 4)
                if 0 <= x < 320 and 0 <= y < 180:
                    self.heat[y, x] += min(dt, .25)

    def background(self, frame):
        camera = terrain() if self.layer == 1 else cv2.resize(frame, (1152, 648))[:, :, ::-1]
        if self.layer == 2:
            return camera
        density = cv2.GaussianBlur(self.heat, (0, 0), 5)
        values = np.sqrt(density / max(.0001, float(density.max())))
        index = cv2.resize((values * 255).astype(np.uint8), (1152, 648))
        heat = self.glow[index]
        if self.layer == 1:
            return cv2.add(camera, heat)
        return cv2.addWeighted(camera, .72, heat, .85, 0)

    def turbines(self, canvas, rpm, dt, demo):
        self.angle = (self.angle + math.tau * rpm * dt / 60) % math.tau
        if not demo and self.layer != 1:
            return
        s = self.scale
        field = canvas.crop(tuple(i*s for i in (24, 96, 1176, 744)))
        pen = ImageDraw.Draw(field, "RGBA")

        def polygon(points, color):
            pen.polygon([(round(x*s), round(y*s)) for x, y in points], color)

        def mill(x, y, radius, phase, color):
            def xy(u, v):
                return x + radius*u, y + radius*v

            base = min(644, y + 1.37*radius)
            polygon([xy(-.018, 0), xy(.018, 0), (x+.04*radius, base), (x-.04*radius, base)], color)
            for blade in range(3):
                a = phase + blade * math.tau / 3
                dx, dy = math.cos(a), math.sin(a)
                shape = [(0, -.012), (.22, -.046), (1, .006), (.95, .016), (.25, .032), (0, .014)]
                polygon([xy(u*dx-v*dy, u*dy+v*dx) for u,v in shape], color)
            hub = .048*radius
            pen.ellipse(((x-hub)*s, (y-hub)*s, (x+hub)*s, (y+hub)*s), GOLD, INK, 2*s)

        if demo:
            for i, (x,y,r) in enumerate([(61,332,39),(173,292,57),(268,352,34),
                                         (859,342,44),(968,288,76),(1097,334,47)]):
                mill(x, y, r, self.angle+i*.7, "#99dbed90")
        x, y = config.TURBINE_CENTER
        mill(.9*x, .9*y, .9*config.ROTOR_RADIUS_PX, self.angle, "#c4edffbc")
        canvas.paste(field, (24*s, 96*s))

    def draw(self, frame, fps, mode, monitor, dt):
        self.elapsed += dt
        self.observe(monitor.visible, dt)
        self.history.append(monitor.turbine.rpm)
        s = self.scale
        canvas = Image.new("RGB", (1600*s, 900*s), INK)
        surface = Image.fromarray(self.background(frame))
        if s > 1:
            surface = surface.resize((1152*s, 648*s), Image.Resampling.BILINEAR)
        canvas.paste(surface, (24*s, 96*s))
        pen = ImageDraw.Draw(canvas, "RGBA")

        def text(x, y, value, size=17, color=WHITE, style="regular", anchor="lm"):
            pen.text((x*s, y*s), str(value), color, font(size*s, style), anchor=anchor)

        def line(coords, color=LINE, width=1):
            pen.line([(int(x*s), int(y*s)) for x, y in coords], color, width*s)

        def box(x, y, w, h, fill=PANEL, radius=10):
            pen.rounded_rectangle((x*s, y*s, (x+w)*s, (y+h)*s), radius*s, fill)

        def point(x, y):
            return 24 + .9*x, 96 + .9*y

        raptor(pen, 59, 44, 68, GOLD, s)
        text(113, 41, "Altamont Pass", 28, WHITE, "bold")
        text(373, 42, "RAPTOR MONITOR", 16, "#68d8e8", "mono")
        text(1176, 41, mode, 16, DIM, "mono", "rm")
        text(1216, 41, f"{fps:4.1f} fps", 16, WHITE, "mono")
        text(1556, 41, f"{int(self.elapsed)//60:02}:{int(self.elapsed)%60:02}", 18, WHITE, "mono", "rm")
        line([(24, 77), (1576, 77)])

        if self.layer == 0:
            for x in range(168, 1176, 144):
                line([(x, 96), (x, 744)], "#ffffff12")
            for y in range(204, 744, 108):
                line([(24, y), (1176, y)], "#ffffff12")
        self.turbines(canvas, monitor.turbine.rpm, dt, mode.startswith("DEMO"))
        cx, cy = point(*config.TURBINE_CENTER)
        r = .9 * config.ROTOR_RADIUS_PX
        bounds = tuple(round(v*s) for v in (cx-r, cy-r, cx+r, cy+r))
        ring = GOLD if monitor.curtailing else "#76dbe8ab"
        for angle in range(0, 360, 6):
            pen.arc(bounds, angle, angle+3, ring, 2*s)
        for angle in range(0, 360, 90):
            pen.arc(bounds, angle-6, angle+6, ring, 4*s)
        line([(cx-9, cy), (cx+9, cy)], WHITE)
        line([(cx, cy-9), (cx, cy+9)], WHITE)
        for number, (bird, flight) in monitor.visible.items():
            selected = bird is monitor.target
            color = GOLD if selected else WHITE
            trail = [point(*p) for p in monitor.paths[number].trail]
            if len(trail) > 1:
                line(trail, color, 2)
            x, y = point(flight["x"], flight["y"])
            if not (24 <= x < 1176 and 96 <= y < 744):
                continue
            if selected and self.layer != 2:
                t = min(5., flight["ttc"])
                dx = .9 * flight.get("vx", 0) * t
                dy = .9 * flight.get("vy", 0) * t
                for j in range(1, 13):
                    u = j/12
                    px, py = x+dx*u, y+dy*u
                    if 30 < px < 1170 and 102 < py < 738:
                        pen.ellipse(((px-2)*s,(py-2)*s,(px+2)*s,(py+2)*s), GOLD)
            span = min(72 if selected else 46, 2*max(6, min(x-24, 1176-x)))
            raptor(pen, x, y, span+7, INK, s)
            raptor(pen, x, y, span, color, s)
            label = f"#{number}  {bird['name']}" if selected else f"#{number}"
            w = int(font(16*s, "bold").getlength(label)/s)+22
            left, top = min(x+19, 1170-w), max(102, y-55) if y > 160 else y+14
            box(left, top, w, 30, "#090909ed", 6)
            text(left+11, top+15, label, 16, color, "bold")
        box(42, 114, 182, 34, "#090909ee")
        text(56, 131, "Marked zone" if self.calibrated else "Virtual zone", 16, WHITE, "bold")
        text(210, 131, "2D", 14, GOLD, "mono", "rm")

        box(1196, 96, 380, 648)
        track_id = next((n for n,(b,_) in monitor.visible.items() if b is monitor.target), None)
        title = f"TRACK   /   {track_id:02d}" if track_id is not None else "BIRD TRACKING"
        text(1220, 128, title, 15, "#68d8e8", "mono")
        raptor(pen, 1510, 132, 89, GOLD if monitor.target else DIM, s)
        target = monitor.target
        text(1220, 174, target["name"] if target else "Watching sky", 24, WHITE, "bold")
        entry = monitor.flight["ttc"] if target else math.inf
        rows = [("Visible tracks", len(monitor.visible)),
                ("Detector score", f"{target['conf']:.0%}" if target and not mode.startswith("DEMO") else "—"),
                ("Projected entry", f"{entry:.1f} s" if math.isfinite(entry) else "—")]
        for i, (key, value) in enumerate(rows):
            y = 220+36*i
            text(1220, y, key, 18, DIM)
            text(1550, y, value, 18, WHITE, "mono", "rm")
        line([(1220, 328), (1550, 328)])
        text(1220, 361, "TURBINE SIMULATION", 15, "#68d8e8", "mono")
        state = "Slowing" if monitor.threat_ids else "Holding" if monitor.curtailing else "Running"
        text(1220, 406, state, 26, GOLD if monitor.curtailing else WHITE, "bold")
        text(1550, 406, f"{monitor.turbine.rpm:.1f} rpm", 19, WHITE, "mono", "rm")
        for y in (457, 493, 529):
            line([(1220, y), (1550, y)])
        if len(self.history) > 1:
            trace = [(1550-2.75*i, 529-72*v/config.NOMINAL_RPM)
                     for i,v in enumerate(reversed(self.history))]
            area = [*trace, (trace[-1][0],529), (1550,529)]
            pen.polygon([(x*s,y*s) for x,y in area], "#ffbb5d17")
            line(trace, GOLD, 2)
            y = trace[0][1]
            pen.ellipse((1546*s, (y-4)*s, 1554*s, (y+4)*s), GOLD)
        text(1220, 555, "Rotor speed  /  last 120 frames", 15, DIM)
        for i,(k,v) in enumerate([("Blade pitch", f"{monitor.turbine.pitch:.1f}°"),
                                  ("Slowdowns", monitor.switch.events),
                                  ("Trigger IDs", ", ".join(map(str, monitor.threat_ids[:4])) or "—")]):
            text(1220, 608+i*44, k, 18, DIM)
            text(1550, 608+i*44, v, 18, WHITE, "mono", "rm")

        text(26, 787, ("Overlay", "Terrain", "Camera")[self.layer], 23, WHITE, "bold")
        if self.layer != 2:
            text(190, 788, "Recent time in view", 17, DIM)
            canvas.paste(self.legend, (386*s, 783*s))
            text(662, 788, "Peak", 16, DIM)
        text(1574, 788, "Dotted path  /  next 5 s" if self.layer != 2 else "Camera  /  heat off", 16, DIM, "mono", "rm")
        line([(24, 822), (1576, 822)])
        for x, key, title in [(26,"H","Change layer"),(238,"R","Clear map"),(432,"Space","Pause"),(607,"Q","Quit")]:
            w = 72 if key == "Space" else 30
            box(x, 843, w, 30, "#193038", 6)
            text(x+w/2, 858, key, 16, WHITE, "mono", "mm")
            text(x+w+11, 858, title, 17, DIM)
        text(1574, 858, "ILLUSTRATIVE TERRAIN   /   2D TRACKS" if self.layer == 1 else "ALTAMONT PASS   /   CA", 15, GOLD, "mono", "rm")
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
