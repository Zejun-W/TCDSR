"""Recreate Figures 5 to 8 from the accompanying aggregate values."""

import csv
import math
from pathlib import Path

import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

BASE = Path(__file__).resolve().parent
OUT = BASE / "output"
FONT = {"R": "Times-Roman", "B": "Times-Bold"}
FONT_FILES = {"R": "LiberationSerif-Regular.ttf", "B": "LiberationSerif-Bold.ttf"}


def register_fonts():
    """Prefer local Liberation Serif fonts when supplied with the script."""
    paths = {key: BASE / "fonts" / filename for key, filename in FONT_FILES.items()}
    if all(path.exists() for path in paths.values()):
        for key, path in paths.items():
            pdfmetrics.registerFont(TTFont(key, str(path)))
            FONT[key] = key


DS = ["ciao", "epinions", "yelp"]
ARMS = ["G0", "G1", "G5", "G7"]
GROUPS = ["Least active", "Sparse", "Medium", "Active"]
METHODS = ["G0", "G1", "G5", "Profile56", "G7"]
EPOCHS = [4, 10, 20, 35, 55]
RATES = (0, 10, 20, 40)


def rows(filename, expected):
    with (BASE / filename).open(encoding="utf-8-sig", newline="") as handle:
        data = list(csv.DictReader(handle))
    if len(data) != expected:
        raise ValueError(f"{filename} needs {expected} rows")
    return data


def bounded(value, low=0, high=1):
    number = float(value)
    if not low <= number <= high:
        raise ValueError(f"Value outside [{low}, {high}]: {number}")
    return number


def keyed(data, expected):
    if set(data) != expected:
        raise ValueError("Check for missing, duplicate or unknown data keys")
    return data


def activity():
    values = {
        (s["dataset"], s["activity_group"], s["method"]): bounded(s["mean_ndcg20"])
        for s in rows("fig05_activity.csv", 48)
    }
    return keyed(values, {(d, g, a) for d in DS for g in GROUPS for a in ARMS})


def added_links():
    values = {}
    for s in rows("fig06_added_links.csv", 12):
        rate = int(s["added_links_pct"])
        mean = bounded(s["mean_change_pct"], -100, 100)
        sd = bounded(s["sample_sd_pp"], 0, 100) if rate else None
        if not rate and (mean != 0 or s["sample_sd_pp"]):
            raise ValueError("The baseline needs zero change and a blank SD")
        values[s["dataset"], rate] = mean, sd
    return keyed(values, {(d, rate) for d in DS for rate in RATES})


def jaccard():
    # Each panel has one link-level correlation, repeated for its 12 bins.
    table = {
        (s["dataset"], int(s["multiplier_bin"])): s for s in rows("fig07_jaccard.csv", 36)
    }
    keyed(table, {(d, i) for d in DS for i in range(1, 13)})
    result = {}
    for d in DS:
        records = [table[d, i] for i in range(1, 13)]
        (rho,) = {bounded(s["link_spearman_rho"], -1, 1) for s in records}
        points = []
        for s in records:
            lo = bounded(s["ci95_lower"])
            hi = bounded(s["ci95_upper"])
            mean = bounded(s["mean_jaccard"], lo, hi)
            points.append(dict(mean=mean, lo=lo, hi=hi))
        result[d] = rho, points
    return result


def validation():
    table = {
        (s["dataset"], s["method"], int(s["epoch"])): bounded(s["mean_validation_ndcg20"])
        for s in rows("fig08_validation.csv", 75)
    }
    keyed(table, {(d, a, e) for d in DS for a in METHODS for e in EPOCHS})
    return {(d, a): [table[d, a, e] for e in EPOCHS] for d in DS for a in METHODS}


# Drawing coordinates are in points, measured from the top left of the figure.
INK = "#171B20"
GRID = "#BECBD5"
AXIS = "#26333F"
EL = ["#1E4E79", "#5F5148", "#176B5A", "#945217"]
FL = ["#B7D7F0", "#F1E4D5", "#96D6C6", "#F6BE7A"]


def begin(fn, width, height, title):
    global name, W, H, c
    name, W, H = fn, width, height
    c = Canvas(
        str(OUT / (fn + ".pdf")), pagesize=(W, H), invariant=True, initialFontName=FONT["R"]
    )
    c.setTitle(title)
    c.setAuthor("")
    c.setLineJoin(1)
    rect(0, 0, W, H, "#FFFFFF")


def end():
    c.showPage()
    c.save()
    with pymupdf.open(OUT / (name + ".pdf")) as doc:
        page = doc[0]
        page.get_pixmap(dpi=720, alpha=False).save(OUT / (name + ".png"))
    print(f"{name}  {W} x {H} pt")


def txt(x, y, value, size=8.4, align="c", face="R", angle=0, color=INK):
    c.saveState()
    c.translate(x, H - y)
    c.rotate(angle)
    c.setFont(FONT[face], size)
    c.setFillColor(HexColor(color))
    {"c": c.drawCentredString, "l": c.drawString, "r": c.drawRightString}[align](
        0, 0, str(value)
    )
    c.restoreState()


def stroke(col, lw, dash=()):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.setDash(list(dash))


def line(x, y, u, v, col=AXIS, lw=0.6, dash=()):
    stroke(col, lw, dash)
    c.line(x, H - y, u, H - v)


def rect(x, y, w, h, fill, edge=None, lw=0.6):
    if fill:
        c.setFillColor(HexColor(fill))
    if edge:
        stroke(edge, lw)
    c.rect(x, H - y - h, w, h, stroke=int(bool(edge)), fill=int(bool(fill)))


def poly(points, fill=None, edge=None, lw=0.6, dash=()):
    path = c.beginPath()
    for j, (x, y) in enumerate(points):
        (path.lineTo if j else path.moveTo)(x, H - y)
    if fill:
        path.close()
        c.setFillColor(HexColor(fill))
    if edge:
        stroke(edge, lw, dash)
    c.drawPath(path, stroke=int(bool(edge)), fill=int(bool(fill)))


def dot(x, y, r, fill, edge=None, lw=0.6):
    if edge:
        stroke(edge, lw)
    if fill:
        c.setFillColor(HexColor(fill))
    c.circle(x, H - y, r, stroke=int(bool(edge)), fill=int(bool(fill)))


def ticks(x, y, s, size=8.4):
    line(x - 1.9, y, x, y)
    txt(x - 3.4, y + size * 0.31, s, size, "r")


def xtick(x, y, s, size=8.4):
    line(x, y, x, y + 1.9)
    txt(x, y + size + 2.0, s, size)


def axes(L, R, T, B):
    line(L, T, L, B + 0.3)
    line(L, B, R, B)


def grid(L, R, y):
    line(L, y, R, y, GRID, 0.42, (1.7, 1.3))


def bar(x, y, w, h, i):
    edge = EL[i]
    rect(x, y, w, h, FL[i])
    if i == 1:
        cols = max(1, round(w / 3.65))
        dx = w / cols
        for k in range(cols):
            for j in range(math.ceil(h / 3.65)):
                z = 1.6 + j * 3.65
                if z < h - 0.5:
                    dot(x + dx * (k + 0.5), y + z, 0.45, edge)
    else:
        step = (6.5 if i == 2 else 5.5) if w > 5 else (4.6 if i == 2 else 3.4)
        for k in range(math.ceil((w + h) / step)):
            z = step * 0.42 + k * step
            if z >= w + h:
                break
            u, v = max(0, z - h), min(w, z)
            if i in (0, 2):
                line(x + u, y + z - u, x + v, y + z - v, edge, 0.39)
            if i in (2, 3):
                line(x + w - u, y + z - u, x + w - v, y + z - v, edge, 0.39)
    rect(x, y, w, h, None, edge, 0.55)


def draw_series(coords, i):
    col = ["#566473", "#845C92", "#167465", "#C35C1B", "#144F81"][i]
    lw = 0.9 if i < 3 else 1.14
    poly(coords, edge=col, lw=lw, dash=[(2.2, 1.55), (3, 1.5), (1.25, 1.45), (), ()][i])
    for x, y in coords:
        if i == 0:
            rect(x - 2.25, y - 2.25, 4.5, 4.5, "#FFFFFF", col, 0.78)
        if i == 1:
            poly([(x, y - 2.27), (x - 2.1, y + 1.63), (x + 2.1, y + 1.63)], col)
        if i == 2:
            poly(
                [(x, y - 2.82), (x - 2.82, y), (x, y + 2.82), (x + 2.82, y)],
                "#FFFFFF",
                col,
                0.82,
            )
        if i == 3:
            poly([(x, y + 2.03), (x - 1.95, y - 1.25), (x + 1.95, y - 1.25)], col)
        if i == 4:
            dot(x, y, 1.5, col)


def plot5(vals):
    height = 134
    begin("Fig05", 475, height, "Mean NDCG@20 by training activity")
    gap = 52
    for j, a in enumerate(ARMS):
        x = W / 2 - gap * 1.5 - 13.5 + gap * j
        bar(x, 3.1, 12.6, 6.2, j)
        txt(x + 16.4, 9.1, a, 9, "l")
    txt(8.3, (H - 10) / 2, "NDCG@20", 9.1, angle=90)
    txt((W + 24) / 2, H - 3.4, "Training activity", 9.3)
    for i, d in enumerate(DS):
        L = 31 + 150 * i
        R = L + 140
        T = 17
        B = H - 26
        X = lambda j: L + (R - L) * (j + 0.5) / 4
        Y = lambda v: B - (B - T) * v / 0.177
        for tick in [0, 0.04, 0.08, 0.12, 0.16]:
            if tick and tick < 0.16:
                grid(L, R, Y(tick))
            if i == 0:
                ticks(L, Y(tick), f"{tick:.2f}")
        axes(L, R, T, B)
        txt(L + 3.6, T + 9.5, d.capitalize(), 9.6, "l", "B")
        bw = (R - L) / 4 * 0.188
        for j, g in enumerate(GROUPS):
            for k, a in enumerate(ARMS):
                h = Y(vals[d, g, a])
                assert T < h < B
                bar(X(j) + (k - 2) * bw, h, bw, B - h, k)
            xtick(X(j), B, g, 8.4)
    end()


def plot6(vals):
    begin("Fig06", 252, 137, "Relative change in NDCG@20 after adding social links")
    left = 32.0
    gap = 9
    pw = (W - left - gap * 2 - 3) / 3
    T = 15
    B = H - 26
    Y = lambda v: T + (0.235 - v) / 1.27 * (B - T)
    txt(8.2, H / 2 - 1.0, "Relative change in NDCG@20 (%)", 8.5, angle=90)
    txt((W + left) / 2, H - 3.6, "Added social links (%)", 9.2)
    for panel, d in enumerate(DS):
        L = left + panel * (gap + pw)
        R = L + pw
        rates = RATES

        # The last interval spans 20 percentage points, twice the first two.
        def X(r):
            return L + 5 + (pw - 10) * (r - rates[0]) / (rates[-1] - rates[0])

        intervals = [X(b) - X(a) for a, b in zip(rates, rates[1:])]
        assert math.isclose(intervals[0], intervals[1])
        assert math.isclose(intervals[2], 2 * intervals[1])
        col = [EL[0], EL[2], EL[3]][panel]
        fill = [FL[0], FL[2], FL[3]][panel]
        txt((L + R) / 2, 9.8, d.capitalize(), 9.8, "c", "B")
        for i in range(-5, 2):
            y = Y(i * 0.2)
            if i:
                grid(L, R, y)
            else:
                line(L, y, R, y, "#616B79", 0.65)
            if not panel:
                ticks(L, y, f"{i * 0.2:.1f}".replace("-", "−") if i else "0")
        axes(L, R, T, B)
        for r in rates:
            xtick(X(r), B, str(r))
        poly([(X(r), Y(vals[d, r][0])) for r in rates], edge=col, lw=1.12)
        for r in rates:
            v, sd = vals[d, r]
            x = X(r)
            y = Y(v)
            if sd:
                assert T < Y(v + sd) < y < Y(v - sd) < B
                line(x, Y(v + sd), x, Y(v - sd), col, 0.85)
                for z in [Y(v + sd), Y(v - sd)]:
                    line(x - 3, z, x + 3, z, col, 0.85)
            if panel == 0:
                rect(x - 1.85, y - 1.85, 3.7, 3.7, fill, col, 0.85)
            if panel == 1:
                poly(
                    [(x - 2.45, y), (x, y - 2.45), (x + 2.45, y), (x, y + 2.45)],
                    fill,
                    col,
                    0.85,
                )
            if panel == 2:
                dot(x, y, 1.58, fill, col, 0.85)
    end()


def plot7(vals):
    begin("Fig07", 252, 128, "Mean Jaccard similarity by edge multiplier bin")
    T = 26
    B = H - 26
    left = 30.5
    gap = 23.5
    pw = (W - left - gap * 2 - 4) / 3
    txt(8.0, (B + T) / 2, "Mean Jaccard similarity", 8.8, angle=90)
    txt((W + 12) / 2, H - 3.6, "Edge multiplier bin", 9.2)
    for i, d in enumerate(DS):
        L = left + i * (gap + pw)
        R = L + pw
        rho, pts = vals[d]
        col = ["#892B83", "#B75717", "#D22F56"][i]
        fill = ["#E7C8E6", "#FAD9BE", "#F9C9D4"][i]
        top = [0.04, 0.022, 0.08][i]
        X = lambda j: L + 2.2 + (pw - 4.4) * j / 11
        Y = lambda v: B - v / top * (B - T)
        txt((L + R) / 2, 9.5, d.capitalize(), 9.8, "c", "B")
        txt((L + R) / 2, 19.2, f"ρ = {rho:.5f}", 8.5)
        for k in range(5 if i != 1 else 3):
            v = k * [0.01, 0.01, 0.02][i]
            y = Y(v)
            if k:
                grid(L, R, y)
            ticks(L, y, f"{v:.2f}")
        axes(L, R, T, B)
        for j in [0, 3, 7, 11]:
            xtick(X(j), B, str(j + 1))
        assert all((T < Y(p["hi"]) < Y(p["lo"]) < B for p in pts))
        poly(
            [(X(j), Y(p["hi"])) for j, p in enumerate(pts)]
            + [(X(j), Y(pts[j]["lo"])) for j in reversed(range(12))],
            fill,
        )
        poly([(X(j), Y(p["mean"])) for j, p in enumerate(pts)], edge=col, lw=1.03)
        for j, p in enumerate(pts):
            dot(X(j), Y(p["mean"]), 1.28, col)
    end()


def plot8(vals):
    begin("Fig08", 475, 139, "Validation NDCG@20 by scorer training epoch")
    margin = 16
    sw = 16
    size = 9
    lens = [
        pdfmetrics.stringWidth(METHODS[k], FONT["B" if k >= 3 else "R"], size) + sw + 6
        for k in (4, 3, 2, 1, 0)
    ]
    x = (W - sum(lens) - margin * 4) / 2
    for j, k in enumerate((4, 3, 2, 1, 0)):
        draw_series([(x, 6.6), (x + sw, 6.6)], k)
        txt(x + sw + 6, 9.4, METHODS[k], size, "l", "B" if k >= 3 else "R")
        x += lens[j] + margin
    txt(8.3, (H - 3) / 2, "Validation NDCG@20", 9.2, angle=90)
    txt((W + 20) / 2, H - 3.5, "Scorer training epoch", 9.2)
    for i, d in enumerate(DS):
        L = 35 + 157.5 * i
        R = L + 122
        T = 30
        B = H - 26
        lo, step = [(0.08, 0.003), (0.067, 0.0015), (0.106, 0.003)][i]
        X = lambda e: L + 4 + (R - L - 8) * (e - 4) / 51
        Y = lambda v: B - 2 - (B - T - 7) * (v - lo) / (step * 4)
        txt((L + R) / 2, T - 2.0, d.capitalize(), 9.8, "c", "B")
        for k in range(5):
            v = lo + k * step
            if k:
                grid(L, R, Y(v))
            ticks(L, Y(v), f"{v:.4f}" if i == 1 else f"{v:.3f}", 8.3)
        axes(L, R, T, B)
        for e in EPOCHS:
            xtick(X(e), B, str(e))
        for k, label in enumerate(METHODS):
            coords = [(X(e), Y(v)) for e, v in zip(EPOCHS, vals[d, label])]
            assert all((T < y - 2 and y + 2.4 < B for x, y in coords))
            draw_series(coords, k)
    end()


def main():
    values = activity(), added_links(), jaccard(), validation()
    register_fonts()
    OUT.mkdir(exist_ok=True)
    for plot, values_for_figure in zip((plot5, plot6, plot7, plot8), values):
        plot(values_for_figure)


if __name__ == "__main__":
    main()
