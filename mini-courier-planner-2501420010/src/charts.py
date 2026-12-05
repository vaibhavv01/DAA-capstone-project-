"""Pure-Python SVG and PNG chart generator (zero external plotting dependencies)."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


# Minimal crisp 5x7 uppercase/numeric bitmap font for PNG chart labels
_FONT_5X7: Dict[str, List[str]] = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "00100", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00100", "00100", "01000", "10000", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}

PALETTE: List[Tuple[int, int, int]] = [
    (37, 99, 235),   # Blue
    (16, 185, 129),  # Emerald
    (239, 68, 68),   # Red
    (245, 158, 11),  # Amber
    (139, 92, 246),  # Violet
]


def _hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


class _Canvas:
    """Simple RGB pixel buffer supporting lines, rectangles, circles, and bitmap text."""

    def __init__(self, width: int, height: int, bg: Tuple[int, int, int] = (255, 255, 255)) -> None:
        self.width = width
        self.height = height
        self.buf = bytearray(bg * (width * height))

    def set_px(self, x: int, y: int, color: Tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self.buf[idx : idx + 3] = bytes(color)

    def fill_rect(self, x: int, y: int, w: int, h: int, color: Tuple[int, int, int]) -> None:
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(self.width, x + w)
        y1 = min(self.height, y + h)
        row_bytes = bytes(color) * max(0, x1 - x0)
        for py in range(y0, y1):
            start = (py * self.width + x0) * 3
            self.buf[start : start + len(row_bytes)] = row_bytes

    def draw_line(self, x0: int, y0: int, x1: int, y1: int, color: Tuple[int, int, int], thickness: int = 1) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        r = thickness // 2
        while True:
            if thickness <= 1:
                self.set_px(x0, y0, color)
            else:
                self.fill_rect(x0 - r, y0 - r, thickness, thickness, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def fill_circle(self, cx: int, cy: int, radius: int, color: Tuple[int, int, int]) -> None:
        r2 = radius * radius
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= r2:
                    self.set_px(cx + dx, cy + dy, color)

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        color: Tuple[int, int, int] = (30, 41, 59),
        scale: int = 1,
        align: str = "left",
    ) -> None:
        upper = text.upper()
        total_w = len(upper) * 6 * scale
        if align == "center":
            x -= total_w // 2
        elif align == "right":
            x -= total_w
        cursor_x = x
        for ch in upper:
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for r_idx, row in enumerate(glyph):
                for c_idx, bit in enumerate(row):
                    if bit == "1":
                        self.fill_rect(cursor_x + c_idx * scale, y + r_idx * scale, scale, scale, color)
            cursor_x += 6 * scale

    def write_png(self, path: Path) -> None:
        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        raw_rows = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw_rows.append(0)
            start = y * stride
            raw_rows.extend(self.buf[start : start + stride])

        ihdr = struct.pack("!IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        idat = zlib.compress(bytes(raw_rows), level=6)
        png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png_bytes)


def save_line_chart(
    svg_path: str | Path,
    png_path: str | Path,
    title: str,
    x_label: str,
    y_label: str,
    x_values: Sequence[int | float | str],
    series: Dict[str, Sequence[float]],
) -> None:
    """Render a multi-series runtime line chart to both SVG and PNG."""
    width, height = 820, 460
    left, right, top, bottom = 85, 40, 65, 95
    plot_w = width - left - right
    plot_h = height - top - bottom

    max_y = max((max(vals) for vals in series.values() if vals), default=1.0)
    if max_y <= 0:
        max_y = 1.0
    max_y *= 1.12

    n_x = len(x_values)
    def x_pos(idx: int) -> float:
        if n_x <= 1:
            return left + plot_w / 2.0
        return left + (idx / (n_x - 1)) * plot_w

    def y_pos(val: float) -> float:
        return top + plot_h - (val / max_y) * plot_h

    # --- SVG generation ---
    svg_parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="bold" fill="#0f172a">{title}</text>',
    ]

    # Grid lines + Y ticks
    ticks = 5
    for t in range(ticks + 1):
        val = (max_y * t) / ticks
        yp = y_pos(val)
        svg_parts.append(f'<line x1="{left}" y1="{yp:.1f}" x2="{left + plot_w}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_parts.append(
            f'<text x="{left - 10}" y="{yp + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#475569">{val:.2f}</text>'
        )

    # Axes
    svg_parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#334155" stroke-width="1.5"/>')
    svg_parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#334155" stroke-width="1.5"/>')

    # X ticks
    for idx, xv in enumerate(x_values):
        xp = x_pos(idx)
        svg_parts.append(f'<line x1="{xp:.1f}" y1="{top + plot_h}" x2="{xp:.1f}" y2="{top + plot_h + 5}" stroke="#334155" stroke-width="1"/>')
        svg_parts.append(
            f'<text x="{xp:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#475569">{xv}</text>'
        )

    svg_parts.append(f'<text x="{left + plot_w / 2}" y="{height - 42}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="#1e293b">{x_label}</text>')
    svg_parts.append(f'<text x="22" y="{top + plot_h / 2}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="#1e293b" transform="rotate(-90 22 {top + plot_h / 2})">{y_label}</text>')

    # Series lines & legend
    legend_x = left
    legend_y = height - 18
    for s_idx, (label, vals) in enumerate(series.items()):
        color = PALETTE[s_idx % len(PALETTE)]
        hex_c = _hex(color)
        pts = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, v in enumerate(vals))
        svg_parts.append(f'<polyline fill="none" stroke="{hex_c}" stroke-width="2.5" points="{pts}"/>')
        for i, v in enumerate(vals):
            svg_parts.append(f'<circle cx="{x_pos(i):.1f}" cy="{y_pos(v):.1f}" r="4" fill="{hex_c}"/>')

        svg_parts.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="14" height="10" rx="2" fill="{hex_c}"/>')
        svg_parts.append(f'<text x="{legend_x + 20}" y="{legend_y - 1}" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#1e293b">{label}</text>')
        legend_x += max(135, len(label) * 8 + 40)

    svg_parts.append("</svg>")
    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(svg_parts), encoding="utf-8")

    # --- PNG generation ---
    canvas = _Canvas(width, height)
    canvas.draw_text(width // 2, 18, title, (15, 23, 42), scale=2, align="center")
    for t in range(ticks + 1):
        val = (max_y * t) / ticks
        yp = int(round(y_pos(val)))
        canvas.draw_line(left, yp, left + plot_w, yp, (226, 232, 240))
        canvas.draw_text(left - 8, yp - 3, f"{val:.2f}", (71, 85, 105), scale=1, align="right")

    canvas.draw_line(left, top, left, top + plot_h, (51, 65, 85), thickness=2)
    canvas.draw_line(left, top + plot_h, left + plot_w, top + plot_h, (51, 65, 85), thickness=2)

    for idx, xv in enumerate(x_values):
        xp = int(round(x_pos(idx)))
        canvas.draw_line(xp, top + plot_h, xp, top + plot_h + 5, (51, 65, 85))
        canvas.draw_text(xp, top + plot_h + 12, str(xv), (71, 85, 105), scale=1, align="center")

    canvas.draw_text(left + plot_w // 2, height - 48, x_label, (30, 41, 59), scale=1, align="center")
    canvas.draw_text(12, top - 16, y_label, (30, 41, 59), scale=1, align="left")

    lx = left
    ly = height - 22
    for s_idx, (label, vals) in enumerate(series.items()):
        color = PALETTE[s_idx % len(PALETTE)]
        for i in range(len(vals) - 1):
            canvas.draw_line(
                int(round(x_pos(i))),
                int(round(y_pos(vals[i]))),
                int(round(x_pos(i + 1))),
                int(round(y_pos(vals[i + 1]))),
                color,
                thickness=2,
            )
        for i, v in enumerate(vals):
            canvas.fill_circle(int(round(x_pos(i))), int(round(y_pos(v))), 4, color)
        canvas.fill_rect(lx, ly, 12, 8, color)
        canvas.draw_text(lx + 18, ly + 1, label, (30, 41, 59), scale=1, align="left")
        lx += max(135, len(label) * 7 + 36)

    canvas.write_png(Path(png_path))


def save_bar_chart(
    svg_path: str | Path,
    png_path: str | Path,
    title: str,
    y_label: str,
    categories: Sequence[str],
    values: Sequence[float],
) -> None:
    """Render a bar chart for pipeline component breakdown to SVG and PNG."""
    width, height = 760, 420
    left, right, top, bottom = 85, 40, 65, 80
    plot_w = width - left - right
    plot_h = height - top - bottom

    max_y = max(values, default=1.0)
    if max_y <= 0:
        max_y = 1.0
    max_y *= 1.18

    n = max(1, len(categories))
    slot_w = plot_w / n
    bar_w = slot_w * 0.52

    svg_parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="bold" fill="#0f172a">{title}</text>',
    ]

    ticks = 5
    for t in range(ticks + 1):
        val = (max_y * t) / ticks
        yp = top + plot_h - (val / max_y) * plot_h
        svg_parts.append(f'<line x1="{left}" y1="{yp:.1f}" x2="{left + plot_w}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg_parts.append(f'<text x="{left - 10}" y="{yp + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#475569">{val:.3f}</text>')

    svg_parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#334155" stroke-width="1.5"/>')
    svg_parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#334155" stroke-width="1.5"/>')
    svg_parts.append(f'<text x="22" y="{top + plot_h / 2}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="600" fill="#1e293b" transform="rotate(-90 22 {top + plot_h / 2})">{y_label}</text>')

    canvas = _Canvas(width, height)
    canvas.draw_text(width // 2, 18, title, (15, 23, 42), scale=2, align="center")
    for t in range(ticks + 1):
        val = (max_y * t) / ticks
        yp = int(round(top + plot_h - (val / max_y) * plot_h))
        canvas.draw_line(left, yp, left + plot_w, yp, (226, 232, 240))
        canvas.draw_text(left - 8, yp - 3, f"{val:.3f}", (71, 85, 105), scale=1, align="right")

    canvas.draw_line(left, top, left, top + plot_h, (51, 65, 85), thickness=2)
    canvas.draw_line(left, top + plot_h, left + plot_w, top + plot_h, (51, 65, 85), thickness=2)
    canvas.draw_text(12, top - 16, y_label, (30, 41, 59), scale=1, align="left")

    for idx, (cat, val) in enumerate(zip(categories, values)):
        color = PALETTE[idx % len(PALETTE)]
        hex_c = _hex(color)
        bx = left + idx * slot_w + (slot_w - bar_w) / 2
        bh = (val / max_y) * plot_h
        by = top + plot_h - bh
        cx = bx + bar_w / 2

        svg_parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{hex_c}"/>')
        svg_parts.append(f'<text x="{cx:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#0f172a">{val:.3f} ms</text>')
        svg_parts.append(f'<text x="{cx:.1f}" y="{top + plot_h + 24}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#1e293b">{cat}</text>')

        canvas.fill_rect(int(round(bx)), int(round(by)), max(1, int(round(bar_w))), max(1, int(round(bh))), color)
        canvas.draw_text(int(round(cx)), max(top, int(round(by)) - 14), f"{val:.3f} MS", (15, 23, 42), scale=1, align="center")
        canvas.draw_text(int(round(cx)), top + plot_h + 16, cat, (30, 41, 59), scale=1, align="center")

    svg_parts.append("</svg>")
    svg_out = Path(svg_path)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(svg_parts), encoding="utf-8")
    canvas.write_png(Path(png_path))
