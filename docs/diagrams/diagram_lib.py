"""Tiny diagram toolkit: one layout -> editable draw.io file, high-resolution PNG (PIL) and SVG.

Text is measured with the same fonts that draw it (Segoe UI, Consolas; Cambria Math as fallback for logic symbols),
so wrapping is identical in the PNG and the SVG; draw.io gets the same line breaks.
Run with the .venv-crystallm environment (Pillow + fontTools).
"""
import html
import os

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

FONTS = "C:/Windows/Fonts/"
FACE = {"reg": "segoeui.ttf", "bold": "segoeuib.ttf", "ital": "segoeuii.ttf", "mono": "consola.ttf", "math": "cambria.ttc"}
FAMILY = {"reg": "Segoe UI", "bold": "Segoe UI", "ital": "Segoe UI", "mono": "Consolas", "math": "Cambria Math"}
_cmap, _font = {}, {}


def cmap(kind):
    if kind not in _cmap:
        _cmap[kind] = set(TTFont(FONTS + FACE[kind], fontNumber=0).getBestCmap())
    return _cmap[kind]


def font(kind, size):
    key = (kind, round(size * 4) / 4)
    if key not in _font:
        _font[key] = ImageFont.truetype(FONTS + FACE[kind], size, index=0) if FACE[kind].endswith("ttc") else ImageFont.truetype(FONTS + FACE[kind], size)
    return _font[key]


def runs(text, kind):
    """split text into runs drawable with kind, falling back to Cambria Math for missing glyphs"""
    out, cur, ck = [], "", None
    for ch in text:
        k = kind if ord(ch) in cmap(kind) or ch == " " else "math"
        if k != ck and cur:
            out.append((cur, ck))
            cur = ""
        cur, ck = cur + ch, k
    if cur:
        out.append((cur, ck))
    return out


def width(text, kind, size):
    """measured at 100 px and scaled, so the same width holds at every render scale"""
    return sum(font(k, 100).getlength(t) * size / 100 for t, k in runs(text, kind))


def wrap(text, kind, size, maxw):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w) if cur else w
        if width(t, kind, size) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


PAL = {  # fill, stroke, title colour
    "ont": ("#EAF1FB", "#2B5C9E", "#1E3F70"),
    "kont": ("#E7F4EC", "#2E7D4F", "#1F5A38"),
    "data": ("#F3F4F6", "#6B7280", "#374151"),
    "eval": ("#FFF6E5", "#B7791F", "#8A5A12"),
    "phys": ("#F1ECF8", "#6B4FA0", "#4C3577"),
    "gen": ("#FCEAF3", "#B83280", "#86215D"),
    "chem": ("#E8F0F8", "#3B6E99", "#264D6E"),
    "out": ("#FFFFFF", "#1F2937", "#111827"),
    "code": ("#F8FAFC", "#94A3B8", "#334155"),
    "check": ("#FFF7E6", "#C08A2B", "#7A5410"),
    "plain": ("#FFFFFF", "#CBD5E1", "#1F2937"),
    "b_grey": ("#ECEDEF", "#7B8088", "#1F2937"),
    "b_navy": ("#E2E6EE", "#1F3A5F", "#1F2937"),
    "b_teal": ("#E1EDEF", "#4A7F8C", "#1F2937"),
    "b_sand": ("#F3EDE2", "#B48A4A", "#1F2937"),
    "b_green": ("#E1EEE6", "#2F6B45", "#1F2937"),
    "b_slate": ("#E6E9EF", "#5B6B8C", "#1F2937"),
    "b_rose": ("#F5E7EA", "#A0485E", "#1F2937"),
    # report style (Phase-2 review deck): pastel fill, mid-tone stroke, dark text
    "r_teal": ("#DDF0EE", "#4E9F98", "#1F2937"),
    "r_yellow": ("#FFF1D2", "#D4A23C", "#1F2937"),
    "r_pink": ("#FBE3EB", "#C0396B", "#1F2937"),
    "r_blue": ("#E2E9F7", "#5B7DBF", "#1F2937"),
    "r_purple": ("#EEE6F6", "#9474C0", "#1F2937"),
    "r_grey": ("#EFEFEF", "#9A9A9A", "#1F2937"),
    "r_white": ("#FFFFFF", "#9A9A9A", "#1F2937"),
}
INK, MUTED, EDGE, HEAD = "#1F2937", "#4B5563", "#475569", "#1F3A5F"


class Diagram:
    def __init__(self, w, h, title, subtitle):
        self.W, self.H, self.items, self.title, self.subtitle = w, h, [], title, subtitle
        self.n = 1

    def _id(self):
        self.n += 1
        return f"n{self.n}"

    # ---------------------------------------------------------------- primitives
    def lane(self, x, y, w, h, title, color=HEAD, style="bar"):
        self.items.append({"t": "lane", "id": self._id(), "x": x, "y": y, "w": w, "h": h, "title": title, "color": color, "style": style})

    def box(self, x, y, w, h, title, lines=(), kind="plain", tsize=15, bsize=13, align="left", badge=None, lw=1.25, dashed=False, valign="top", r=5, shape="rect"):
        """lines: '• text' bullet, '`text' monospace, '#text' bold, '~text' muted italic"""
        b = {"t": "box", "id": self._id(), "x": x, "y": y, "w": w, "h": h, "title": title, "lines": list(lines), "kind": kind,
             "tsize": tsize, "bsize": bsize, "align": align, "badge": badge, "lw": lw, "dashed": dashed, "valign": valign, "r": r, "shape": shape}
        b["layout"] = self._layout(b)
        need = b["layout"][-1][1] + b["layout"][-1][3] * 1.3 + 6 if b["layout"] else 0
        if valign == "middle" and need < h:
            off = (h - need) / 2
            b["layout"] = [(t, yy + off, k, s_, c, xi) for t, yy, k, s_, c, xi in b["layout"]]
        if need > h + 1:
            print(f"  WARNING overflow '{title[:40]}': needs {need:.0f}, has {h}")
        self.items.append(b)
        return b

    def text(self, x, y, w, s, size=11, kind="reg", color=MUTED, align="left"):
        self.items.append({"t": "text", "id": self._id(), "x": x, "y": y, "w": w, "s": s, "size": size, "kind": kind, "color": color, "align": align})

    def edge(self, pts, label=None, dashed=False, color=EDGE, lw=1.6, label_at=None, src=None, dst=None, arrow=True):
        self.items.append({"t": "edge", "id": self._id(), "pts": pts, "label": label, "dashed": dashed, "color": color, "lw": lw,
                           "label_at": label_at, "src": src, "dst": dst, "arrow": arrow})

    # anchor on a box side: side in l r t b, f = fraction along it
    @staticmethod
    def P(b, side, f=0.5):
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        return {"l": (x, y + f * h), "r": (x + w, y + f * h), "t": (x + f * w, y), "b": (x + f * w, y + h)}[side]

    @staticmethod
    def badge_w(t):
        return max(17, width(str(t), "bold", 10) + 10)

    # ---------------------------------------------------------------- layout of a box label
    def _layout(self, b):
        """list of (text, y, kind, size, color, x_indent) relative to the box"""
        pad, out, y = 9, [], 8
        bw = self.badge_w(b["badge"]) + 6 if b["badge"] else 0
        maxw = b["w"] - 2 * pad - bw
        x0 = pad + bw
        if b["title"]:
            for ln in wrap(b["title"], "bold", b["tsize"], maxw):
                out.append((ln, y, "bold", b["tsize"], PAL[b["kind"]][2], x0))
                y += b["tsize"] * 1.3
            y += 3
        for raw in b["lines"]:
            if raw == "":
                y += b["bsize"] * 0.5
                continue
            kind, size, col, ind, s = "reg", b["bsize"], INK, 0, raw
            if raw.startswith("`"):
                kind, size, s = "mono", b["bsize"] - 0.5, raw[1:]
            elif raw.startswith("#"):
                kind, s = "bold", raw[1:]
            elif raw.startswith("~"):
                kind, col, s = "ital", MUTED, raw[1:]
            elif raw.startswith("^"):
                kind, col, s = "reg", MUTED, raw[1:]
            elif raw.startswith("• "):
                ind = 11
            first = True
            for ln in wrap(s[2:] if ind else s, kind, size, maxw - ind):
                out.append(((("• " if first else "") + ln) if ind else ln, y, kind, size, col, x0 + (0 if first or not ind else ind)))
                first = False
                y += size * 1.32
        return [(t, yy, k, s_, c, xi) for t, yy, k, s_, c, xi in out]

    # ---------------------------------------------------------------- PNG
    def png(self, path, scale=2.5):
        S = scale
        img = Image.new("RGB", (int(self.W * S), int(self.H * S)), "white")
        d = ImageDraw.Draw(img)

        def T(x, y, s, kind, size, color, anchor_w=None, align="left"):
            if align == "center" and anchor_w:
                x += (anchor_w - width(s, kind, size)) / 2
            cx, base = x, y + size * 1.0
            for t, k in runs(s, kind):
                d.text((cx * S, base * S), t, font=font(k, size * S), fill=color, anchor="ls")
                cx += width(t, k, size)

        T(30, 18, self.title, "bold", 26, HEAD)
        T(30, 56, self.subtitle, "reg", 13.5, MUTED)
        for it in self.items:
            if it["t"] == "lane":
                x, y, w, h = it["x"], it["y"], it["w"], it["h"]
                if it.get("style") == "dashed":
                    d.rectangle([x * S, y * S, (x + w) * S, (y + h) * S], fill="#FAFBFC")
                    for xx in range(int(x), int(x + w), 9):
                        for yy_ in (y, y + h):
                            d.line([(xx * S, yy_ * S), (min(xx + 5, x + w) * S, yy_ * S)], fill="#9CA3AF", width=int(1 * S))
                    for yy in range(int(y), int(y + h), 9):
                        for xx_ in (x, x + w):
                            d.line([(xx_ * S, yy * S), (xx_ * S, min(yy + 5, y + h) * S)], fill="#9CA3AF", width=int(1 * S))
                    T(x + 14, y + 9, it["title"], "bold", 12, "#4B5563")
                    continue
                if it.get("style") == "frame":
                    c = it["color"]
                    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=4 * S, fill="#FFFFFF")
                    for xx in range(int(x), int(x + w), 8):
                        for yy_ in (y, y + h):
                            d.line([(xx * S, yy_ * S), (min(xx + 4, x + w) * S, yy_ * S)], fill=c, width=max(1, int(1.1 * S)))
                    for yy in range(int(y), int(y + h), 8):
                        for xx_ in (x, x + w):
                            d.line([(xx_ * S, yy * S), (xx_ * S, min(yy + 4, y + h) * S)], fill=c, width=max(1, int(1.1 * S)))
                    T(x + w - 10 - width(it["title"], "bold", 13), y + 6, it["title"], "bold", 13, c)
                    continue
                d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=6 * S, fill="#FAFBFD", outline="#CBD5E1", width=int(1.2 * S))
                d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + 28) * S], radius=6 * S, fill=it["color"])
                d.rectangle([x * S, (y + 20) * S, (x + w) * S, (y + 28) * S], fill=it["color"])
                T(x + 12, y + 5, it["title"], "bold", 13.5, "#FFFFFF")
        for it in self.items:
            if it["t"] == "edge":
                self._png_edge(d, it, S, T)
        for it in self.items:
            if it["t"] == "box":
                x, y, w, h = it["x"], it["y"], it["w"], it["h"]
                fill, stroke, _ = PAL[it["kind"]]
                if it.get("shape") == "cyl":
                    e, lw_ = 7, max(1, int(it["lw"] * S))
                    d.rectangle([x * S, (y + e) * S, (x + w) * S, (y + h - e) * S], fill=fill)
                    d.ellipse([x * S, (y + h - 2 * e) * S, (x + w) * S, (y + h) * S], fill=fill, outline=stroke, width=lw_)
                    d.rectangle([(x + lw_ / S) * S, (y + e) * S, (x + w - lw_ / S) * S, (y + h - e) * S], fill=fill)
                    d.line([(x * S, (y + e) * S), (x * S, (y + h - e) * S)], fill=stroke, width=lw_)
                    d.line([((x + w) * S, (y + e) * S), ((x + w) * S, (y + h - e) * S)], fill=stroke, width=lw_)
                    d.ellipse([x * S, y * S, (x + w) * S, (y + 2 * e) * S], fill=fill, outline=stroke, width=lw_)
                else:
                    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S], radius=max(0.1, it["r"]) * S, fill=fill, outline=stroke, width=max(1, int(it["lw"] * S)))
                if it["dashed"]:
                    for xx in range(int(x), int(x + w), 12):
                        d.line([(xx * S, y * S), (min(xx + 6, x + w) * S, y * S)], fill="white", width=int(it["lw"] * S))
                        d.line([(xx * S, (y + h) * S), (min(xx + 6, x + w) * S, (y + h) * S)], fill="white", width=int(it["lw"] * S))
                for s, yy, k, size, col, xi in it["layout"]:
                    T(x + xi, y + yy, s, k, size, col, w - 2 * xi if it["align"] == "center" else None, it["align"])
                if it["badge"]:
                    bw = self.badge_w(it["badge"])
                    bx, by = x + 8, y + 9
                    d.rounded_rectangle([bx * S, by * S, (bx + bw) * S, (by + 17) * S], radius=8.5 * S, fill=stroke)
                    T(bx, by + 1.5, str(it["badge"]), "bold", 10, "#FFFFFF", bw, "center")
            elif it["t"] == "text":
                for i, ln in enumerate(wrap(it["s"], it["kind"], it["size"], it["w"])):
                    T(it["x"], it["y"] + i * it["size"] * 1.3, ln, it["kind"], it["size"], it["color"], it["w"], it["align"])
        img.save(path, dpi=(int(96 * S), int(96 * S)))

    def _png_edge(self, d, it, S, T):
        pts = it["pts"]
        col = it["color"]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if it["dashed"]:
                import math
                L = math.hypot(x2 - x1, y2 - y1)
                n = max(1, int(L // 9))
                for k in range(0, n, 2):
                    a, b = k / n, min(1, (k + 1) / n)
                    d.line([((x1 + (x2 - x1) * a) * S, (y1 + (y2 - y1) * a) * S), ((x1 + (x2 - x1) * b) * S, (y1 + (y2 - y1) * b) * S)], fill=col, width=int(it["lw"] * S))
            else:
                d.line([(x1 * S, y1 * S), (x2 * S, y2 * S)], fill=col, width=int(it["lw"] * S))
        if it["arrow"]:
            (x1, y1), (x2, y2) = pts[-2], pts[-1]
            import math
            a = math.atan2(y2 - y1, x2 - x1)
            L, Wd = 9, 4.5
            p = [(x2, y2), (x2 - L * math.cos(a) + Wd * math.sin(a), y2 - L * math.sin(a) - Wd * math.cos(a)),
                 (x2 - L * math.cos(a) - Wd * math.sin(a), y2 - L * math.sin(a) + Wd * math.cos(a))]
            d.polygon([(px * S, py * S) for px, py in p], fill=col)
        if it["label"]:
            lx, ly = it["label_at"] or ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2)
            wd = width(it["label"], "ital", 10)
            d.rectangle([(lx - wd / 2 - 3) * S, (ly - 8) * S, (lx + wd / 2 + 3) * S, (ly + 7) * S], fill="white")
            T(lx - wd / 2, ly - 7.5, it["label"], "ital", 10, MUTED)

    # ---------------------------------------------------------------- SVG
    def svg(self, path):
        E = html.escape
        o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" height="{self.H}" viewBox="0 0 {self.W} {self.H}" font-family="Segoe UI, Cambria Math, sans-serif">',
             '<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L10,4 L0,8 z" fill="#475569"/></marker></defs>',
             f'<rect width="{self.W}" height="{self.H}" fill="white"/>']

        def t(x, y, s, kind, size, col, extra=""):
            fam = {"mono": "Consolas, Cambria Math, monospace"}.get(kind, "Segoe UI, Cambria Math, sans-serif")
            wt = ' font-weight="bold"' if kind == "bold" else ""
            st = ' font-style="italic"' if kind == "ital" else ""
            return f'<text x="{x:.1f}" y="{y + size * 1.0:.1f}" font-family="{fam}" font-size="{size}"{wt}{st} fill="{col}"{extra}>{E(s)}</text>'
        o.append(t(30, 18, self.title, "bold", 26, HEAD))
        o.append(t(30, 56, self.subtitle, "reg", 13.5, MUTED))
        for it in self.items:
            if it["t"] == "lane":
                x, y, w, h = it["x"], it["y"], it["w"], it["h"]
                if it.get("style") == "dashed":
                    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FAFBFC" stroke="#9CA3AF" stroke-width="1" stroke-dasharray="5,4"/>')
                    o.append(t(x + 14, y + 9, it["title"], "bold", 12, "#4B5563"))
                    continue
                if it.get("style") == "frame":
                    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#FFFFFF" stroke="{it["color"]}" stroke-width="1.1" stroke-dasharray="4,4"/>')
                    o.append(t(x + w - 10 - width(it["title"], "bold", 13), y + 6, it["title"], "bold", 13, it["color"]))
                    continue
                o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.2"/>')
                o.append(f'<path d="M{x},{y + 28} L{x},{y + 6} Q{x},{y} {x + 6},{y} L{x + w - 6},{y} Q{x + w},{y} {x + w},{y + 6} L{x + w},{y + 28} z" fill="{it["color"]}"/>')
                o.append(t(x + 12, y + 5, it["title"], "bold", 13.5, "#FFFFFF"))
        for it in self.items:
            if it["t"] == "edge":
                p = " ".join(f"{x},{y}" for x, y in it["pts"])
                da = ' stroke-dasharray="6,5"' if it["dashed"] else ""
                mk = ' marker-end="url(#a)"' if it["arrow"] else ""
                o.append(f'<polyline points="{p}" fill="none" stroke="{it["color"]}" stroke-width="{it["lw"]}"{da}{mk}/>')
                if it["label"]:
                    lx, ly = it["label_at"] or ((it["pts"][0][0] + it["pts"][1][0]) / 2, (it["pts"][0][1] + it["pts"][1][1]) / 2)
                    wd = width(it["label"], "ital", 10)
                    o.append(f'<rect x="{lx - wd / 2 - 3:.1f}" y="{ly - 8}" width="{wd + 6:.1f}" height="15" fill="white"/>')
                    o.append(t(lx - wd / 2, ly - 7.5, it["label"], "ital", 10, MUTED))
        for it in self.items:
            if it["t"] == "box":
                x, y, w, h = it["x"], it["y"], it["w"], it["h"]
                fill, stroke, _ = PAL[it["kind"]]
                da = ' stroke-dasharray="6,4"' if it["dashed"] else ""
                if it.get("shape") == "cyl":
                    e = 7
                    o.append(f'<path d="M{x},{y + e} L{x},{y + h - e} A{w / 2},{e} 0 0 0 {x + w},{y + h - e} L{x + w},{y + e}" fill="{fill}" stroke="{stroke}" stroke-width="{it["lw"]}"/>')
                    o.append(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="{fill}" stroke="{stroke}" stroke-width="{it["lw"]}"/>')
                else:
                    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{it["r"]}" fill="{fill}" stroke="{stroke}" stroke-width="{it["lw"]}"{da}/>')
                for s, yy, k, size, col, xi in it["layout"]:
                    xx = x + xi + ((w - 2 * xi - width(s, k, size)) / 2 if it["align"] == "center" else 0)
                    o.append(t(xx, y + yy, s, k, size, col))
                if it["badge"]:
                    bw = self.badge_w(it["badge"])
                    o.append(f'<rect x="{x + 8}" y="{y + 9}" width="{bw:.1f}" height="17" rx="8.5" fill="{stroke}"/>')
                    o.append(t(x + 8 + (bw - width(str(it["badge"]), "bold", 10)) / 2, y + 10.5, str(it["badge"]), "bold", 10, "#FFFFFF"))
            elif it["t"] == "text":
                for i, ln in enumerate(wrap(it["s"], it["kind"], it["size"], it["w"])):
                    xx = it["x"] + ((it["w"] - width(ln, it["kind"], it["size"])) / 2 if it["align"] == "center" else 0)
                    o.append(t(xx, it["y"] + i * it["size"] * 1.3, ln, it["kind"], it["size"], it["color"]))
        o.append("</svg>")
        open(path, "w", encoding="utf-8").write("\n".join(o))

    # ---------------------------------------------------------------- draw.io
    def drawio(self, path, name):
        E = lambda s: html.escape(s, quote=True)
        cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']

        def cell(i, value, style, x, y, w, h):
            cells.append(f'<mxCell id="{i}" value="{E(value)}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        cell("title", f'<b style="font-size:26px;color:{HEAD}">{html.escape(self.title)}</b><br><span style="font-size:13.5px;color:{MUTED}">{html.escape(self.subtitle)}</span>',
             "text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;fontFamily=Segoe UI;", 24, 12, self.W - 60, 70)
        boxes = {}
        for it in self.items:
            if it["t"] == "lane":
                x, y, w, h = it["x"], it["y"], it["w"], it["h"]
                if it.get("style") == "frame":
                    cell(it["id"], f"<b>{html.escape(it['title'])}</b>", f"rounded=1;arcSize=2;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={it['color']};dashed=1;align=right;verticalAlign=top;spacingRight=10;spacingTop=2;fontSize=13;fontColor={it['color']};fontFamily=Segoe UI;", x, y, w, h)
                    continue
                if it.get("style") == "dashed":
                    cell(it["id"], f"<b>{html.escape(it['title'])}</b>", "rounded=0;whiteSpace=wrap;html=1;fillColor=#FAFBFC;strokeColor=#9CA3AF;dashed=1;align=left;verticalAlign=top;spacingLeft=14;spacingTop=4;fontSize=12;fontColor=#4B5563;fontFamily=Segoe UI;", x, y, w, h)
                    continue
                cell(it["id"] + "b", "", "rounded=1;arcSize=1;whiteSpace=wrap;html=1;fillColor=#FAFBFD;strokeColor=#CBD5E1;", x, y, w, h)
                cell(it["id"], f"<b>{html.escape(it['title'])}</b>", f"rounded=0;whiteSpace=wrap;html=1;fillColor={it['color']};strokeColor=none;fontColor=#FFFFFF;fontSize=13.5;align=left;spacingLeft=10;fontFamily=Segoe UI;", x, y, w, 28)
        for it in self.items:
            if it["t"] == "box":
                fill, stroke, tcol = PAL[it["kind"]]
                parts = []
                if it["title"]:
                    parts.append(f'<b style="font-size:{it["tsize"]}px;color:{tcol}">{html.escape(it["title"])}</b>')
                for raw in it["lines"]:
                    if raw == "":
                        parts.append('<span style="font-size:5px"> </span>')
                    elif raw.startswith("`"):
                        parts.append(f'<span style="font-family:Consolas;font-size:{it["bsize"] - 0.5}px">{html.escape(raw[1:])}</span>')
                    elif raw.startswith("#"):
                        parts.append(f'<b style="font-size:{it["bsize"]}px">{html.escape(raw[1:])}</b>')
                    elif raw.startswith("~"):
                        parts.append(f'<i style="font-size:{it["bsize"]}px;color:{MUTED}">{html.escape(raw[1:])}</i>')
                    elif raw.startswith("^"):
                        parts.append(f'<span style="font-size:{it["bsize"]}px;color:{MUTED}">{html.escape(raw[1:])}</span>')
                    else:
                        parts.append(f'<span style="font-size:{it["bsize"]}px">{html.escape(raw)}</span>')
                al = "center" if it["align"] == "center" else "left"
                st = ("shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=7;" if it.get("shape") == "cyl" else "") + (f"rounded={1 if it['r'] > 0.5 else 0};arcSize=4;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={it['lw']};fontFamily=Segoe UI;"
                      f"fontColor={INK};align={al};verticalAlign={'middle' if it['valign'] == 'middle' else 'top'};spacingLeft={9 + (self.badge_w(it['badge']) + 6 if it['badge'] else 0):.0f};spacingRight=9;spacingTop=4;" + ("dashed=1;" if it["dashed"] else ""))
                cell(it["id"], "<br>".join(parts), st, it["x"], it["y"], it["w"], it["h"])
                boxes[it["id"]] = it
                if it["badge"]:
                    cell(it["id"] + "k", f"<b>{it['badge']}</b>", f"rounded=1;arcSize=50;whiteSpace=wrap;html=1;fillColor={stroke};strokeColor=none;fontColor=#FFFFFF;fontSize=10;fontFamily=Segoe UI;", it["x"] + 8, it["y"] + 9, round(self.badge_w(it['badge'])), 17)
            elif it["t"] == "text":
                cell(it["id"], html.escape(it["s"]), f"text;html=1;whiteSpace=wrap;align={it['align']};verticalAlign=top;fontFamily=Segoe UI;fontSize={it['size']};fontColor={it['color']};" + ("fontStyle=1;" if it["kind"] == "bold" else "fontStyle=2;" if it["kind"] == "ital" else ""),
                     it["x"], it["y"], it["w"], 40)
        for it in self.items:
            if it["t"] == "edge":
                pts = it["pts"]
                st = (f"edgeStyle=none;rounded=0;html=1;endArrow={'block' if it['arrow'] else 'none'};endFill=1;strokeColor={it['color']};strokeWidth={it['lw']};"
                      "fontSize=10;fontStyle=2;fontColor=#4B5563;labelBackgroundColor=#FFFFFF;fontFamily=Segoe UI;" + ("dashed=1;" if it["dashed"] else ""))
                geo = f'<mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/><mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>'
                if len(pts) > 2:
                    geo += "<Array as=\"points\">" + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1]) + "</Array>"
                geo += "</mxGeometry>"
                cells.append(f'<mxCell id="{it["id"]}" value="{E(it["label"] or "")}" style="{st}" edge="1" parent="1">{geo}</mxCell>')
        xml = (f'<mxfile host="app.diagrams.net"><diagram name="{E(name)}" id="{name.replace(" ", "_")}">'
               f'<mxGraphModel dx="{self.W}" dy="{self.H}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" '
               f'pageWidth="{self.W}" pageHeight="{self.H}" math="0" shadow="0"><root>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
        open(path, "w", encoding="utf-8").write(xml)

    def save(self, base, name):
        self.drawio(base + ".drawio", name)
        self.svg(base + ".svg")
        self.png(base + ".png")
        print("wrote", base + ".{drawio,svg,png}")
