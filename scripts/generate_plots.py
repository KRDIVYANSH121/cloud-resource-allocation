"""
Publication-Grade Plotting Generator for Cloud Resource Allocation.
Generates IEEE conference-standard 300 DPI figures in SVG (vector), PDF (vector), and PNG (raster)
formats with serif typography (Times New Roman / 5x7 bitmap fallback), colorblind-safe palettes
(Okabe-Ito), shaded error bands with /ExtGState opacity, dashed lines, rotated Y-axis labels,
dynamic data-driven bounds/callouts, and Track B greedy match-rate analysis.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import zlib
from typing import Any, Dict, List, Optional, Tuple


# Colorblind-safe Okabe-Ito Palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#222222",
    "dark_gray": "#444444",
    "light_gray": "#E5E5E5",
    "white": "#FFFFFF",
}


# 5x7 Bitmap Font (7 rows of 5-bit masks, MSB = leftmost pixel) covering ASCII 0x20..0x7E
_FONT_5X7: Dict[str, Tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04),
    '"': (0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00),
    "#": (0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A),
    "$": (0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "&": (0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D),
    "'": (0x06, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "*": (0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06),
    "/": (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    ":": (0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00),
    ";": (0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "?": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04),
    "@": (0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "\\": (0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "^": (0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "`": (0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00),
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08),
    "g": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11),
    "n": (0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
    "{": (0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02),
    "|": (0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "}": (0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08),
    "~": (0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00),
}


def _normalize_text_ascii(text: str) -> str:
    """Converts common mathematical/Greek Unicode glyphs into ASCII equivalents."""
    return (
        text.replace("\u2248", "~")
        .replace("\u00b2", "^2")
        .replace("\u00b3", "^3")
        .replace("\u2074", "^4")
        .replace("\u2075", "^5")
        .replace("\u03bc", "u")
        .replace("\u00b5", "u")
        .replace("\u03c3", "std")
        .replace("\u03b1", "alpha")
        .replace("\u03a3", "Sum")
        .replace("\u2265", ">=")
        .replace("\u2264", "<=")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2022", "*")
        .replace("\u00b7", "*")
        .replace("\u00b1", "+/-")
        .replace("\u221d", "~")
    )


def hex_to_rgb(hex_code: str) -> Tuple[int, int, int]:
    hex_code = hex_code.lstrip("#")
    return int(hex_code[0:2], 16), int(hex_code[2:4], 16), int(hex_code[4:6], 16)


def hex_to_pdf_rgb(hex_code: str) -> Tuple[float, float, float]:
    r, g, b = hex_to_rgb(hex_code)
    return r / 255.0, g / 255.0, b / 255.0


def _nice_ceil(val: float, default: float = 1.0) -> float:
    """Rounds a positive value up to a clean IEEE tick ceiling (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10 * 10^k)."""
    if not math.isfinite(val) or val <= 0.0:
        return default
    exp = math.floor(math.log10(val))
    base = 10.0 ** exp
    frac = val / base
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if frac <= step + 1e-12:
            return step * base
    return 10.0 * base


def _format_time_ms(ms: float) -> str:
    """Formats millisecond tick labels cleanly."""
    if ms >= 1000.0:
        sec = ms / 1000.0
        return f"{int(sec)} s" if abs(sec - round(sec)) < 1e-6 else f"{sec:g} s"
    if ms >= 1.0:
        return f"{int(ms)} ms" if abs(ms - round(ms)) < 1e-6 else f"{ms:g} ms"
    return f"{ms:g} ms"


def _resolve_dist(mapping: Dict[str, Any], aliases: List[str]) -> Optional[Any]:
    """Resolves a distribution key across hyphenated/underscored variants."""
    for alias in aliases:
        if alias in mapping:
            return mapping[alias]
    return None


# -----------------------------------------------------------------------------
# Raster Image Canvas for 300 DPI PNG Generation
# -----------------------------------------------------------------------------

class RasterCanvas:
    """In-memory 24-bit RGB rasterizer for generating crisp 300 DPI PNG images."""

    def __init__(self, width: int, height: int, bg_color: str = "#FFFFFF") -> None:
        self.width = width
        self.height = height
        self.bg_rgb = hex_to_rgb(bg_color)
        self.pixels = bytearray(self.bg_rgb * (width * height))

    def set_pixel(self, x: int, y: int, r: int, g: int, b: int) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self.pixels[idx] = r
            self.pixels[idx + 1] = g
            self.pixels[idx + 2] = b

    def blend_pixel(self, x: int, y: int, r: int, g: int, b: int, alpha: float) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            bg_r = self.pixels[idx]
            bg_g = self.pixels[idx + 1]
            bg_b = self.pixels[idx + 2]
            self.pixels[idx] = int(r * alpha + bg_r * (1.0 - alpha))
            self.pixels[idx + 1] = int(g * alpha + bg_g * (1.0 - alpha))
            self.pixels[idx + 2] = int(b * alpha + bg_b * (1.0 - alpha))

    def draw_line(self, x0: int, y0: int, x1: int, y1: int, color_hex: str, width: int = 1, dashed: bool = False) -> None:
        r, g, b = hex_to_rgb(color_hex)
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        half_w = max(0, width // 2)
        step = 0
        while True:
            if not dashed or (step % 8) < 4:
                for wx in range(-half_w, half_w + 1):
                    for wy in range(-half_w, half_w + 1):
                        self.set_pixel(x0 + wx, y0 + wy, r, g, b)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
            step += 1

    def draw_rect(self, x: int, y: int, w: int, h: int, color_hex: str, fill: bool = True) -> None:
        r, g, b = hex_to_rgb(color_hex)
        for py in range(y, y + h):
            for px in range(x, x + w):
                if fill or (px == x or px == x + w - 1 or py == y or py == y + h - 1):
                    self.set_pixel(px, py, r, g, b)

    def draw_filled_polygon(self, points: List[Tuple[int, int]], color_hex: str, alpha: float = 0.25) -> None:
        if len(points) < 3:
            return
        r, g, b = hex_to_rgb(color_hex)
        min_y = max(0, min(p[1] for p in points))
        max_y = min(self.height - 1, max(p[1] for p in points))

        for y in range(min_y, max_y + 1):
            nodes: List[int] = []
            j = len(points) - 1
            for i in range(len(points)):
                p1 = points[i]
                p2 = points[j]
                if (p1[1] < y <= p2[1]) or (p2[1] < y <= p1[1]):
                    x = int(p1[0] + (y - p1[1]) / (p2[1] - p1[1]) * (p2[0] - p1[0]))
                    nodes.append(x)
                j = i
            nodes.sort()
            for k in range(0, len(nodes) - 1, 2):
                x_start = max(0, nodes[k])
                x_end = min(self.width - 1, nodes[k + 1])
                for px in range(x_start, x_end + 1):
                    self.blend_pixel(px, y, r, g, b, alpha)

    def draw_circle(self, cx: int, cy: int, radius: int, fill_color: str, stroke_color: str = "#FFFFFF") -> None:
        fr, fg, fb = hex_to_rgb(fill_color)
        sr, sg, sb = hex_to_rgb(stroke_color)
        r2 = radius * radius
        out_r2 = (radius + 1) * (radius + 1)
        for y in range(cy - radius - 1, cy + radius + 2):
            for x in range(cx - radius - 1, cx + radius + 2):
                dist2 = (x - cx) ** 2 + (y - cy) ** 2
                if dist2 <= r2:
                    self.set_pixel(x, y, fr, fg, fb)
                elif dist2 <= out_r2:
                    self.set_pixel(x, y, sr, sg, sb)

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        font_size: float = 12.0,
        color_hex: str = "#222222",
        align: str = "left",
        bold: bool = False,
        rotation: float = 0.0,
    ) -> None:
        """Renders crisp 5x7 bitmap text horizontally or rotated -90 degrees with bounds clipping."""
        norm = _normalize_text_ascii(text)
        if not norm:
            return

        r, g, b = hex_to_rgb(color_hex)
        scale = 2 if font_size >= 18.0 else 1
        char_adv = 6 * scale + (1 if bold else 0)
        glyph_h = 7 * scale

        align_norm = align.lower()
        if align_norm == "start":
            align_norm = "left"
        elif align_norm == "middle":
            align_norm = "center"
        elif align_norm == "end":
            align_norm = "right"

        total_w = max(0, len(norm) * char_adv - (1 * scale))
        is_rot_neg90 = round(rotation) == -90

        if not is_rot_neg90:
            if align_norm == "center":
                start_x = int(round(x - total_w / 2.0))
            elif align_norm == "right":
                start_x = int(round(x - total_w))
            else:
                start_x = int(round(x))
            top_y = int(round(y)) - glyph_h

            for idx, ch in enumerate(norm):
                bitmap = _FONT_5X7.get(ch, _FONT_5X7["?"])
                cx = start_x + idx * char_adv
                for ry, row_mask in enumerate(bitmap):
                    for rx in range(5):
                        if (row_mask >> (4 - rx)) & 1:
                            for sy in range(scale):
                                for sx in range(scale):
                                    px = cx + rx * scale + sx
                                    py = top_y + ry * scale + sy
                                    self.set_pixel(px, py, r, g, b)
                                    if bold:
                                        self.set_pixel(px + 1, py, r, g, b)
        else:
            if align_norm == "center":
                lx_start = -total_w / 2.0
            elif align_norm == "right":
                lx_start = -float(total_w)
            else:
                lx_start = 0.0

            for idx, ch in enumerate(norm):
                bitmap = _FONT_5X7.get(ch, _FONT_5X7["?"])
                base_lx = lx_start + idx * char_adv
                for ry, row_mask in enumerate(bitmap):
                    for rx in range(5):
                        if (row_mask >> (4 - rx)) & 1:
                            for sy in range(scale):
                                for sx in range(scale):
                                    lx = base_lx + rx * scale + sx
                                    ly = ry * scale + sy
                                    px = int(round(x + (ly - glyph_h)))
                                    py = int(round(y - lx))
                                    self.set_pixel(px, py, r, g, b)
                                    if bold:
                                        self.set_pixel(px, py - 1, r, g, b)

    def to_png_bytes(self) -> bytes:
        """Encodes raw RGB pixels into a standard PNG byte stream with 300 DPI metadata."""
        raw_scanlines = bytearray()
        row_stride = self.width * 3
        for y in range(self.height):
            raw_scanlines.append(0)
            idx = y * row_stride
            raw_scanlines.extend(self.pixels[idx : idx + row_stride])

        compressed = zlib.compress(bytes(raw_scanlines), level=6)
        header = b"\x89PNG\r\n\x1a\n"

        ihdr_data = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
        ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)

        phys_data = struct.pack(">IIB", 11811, 11811, 1)
        phys_crc = zlib.crc32(b"pHYs" + phys_data) & 0xFFFFFFFF
        phys_chunk = struct.pack(">I", len(phys_data)) + b"pHYs" + phys_data + struct.pack(">I", phys_crc)

        idat_crc = zlib.crc32(b"IDAT" + compressed) & 0xFFFFFFFF
        idat_chunk = struct.pack(">I", len(compressed)) + b"IDAT" + compressed + struct.pack(">I", idat_crc)

        iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
        iend_chunk = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)

        return header + ihdr_chunk + phys_chunk + idat_chunk + iend_chunk


# -----------------------------------------------------------------------------
# Vector PDF Generator for Publication Figures
# -----------------------------------------------------------------------------

class PDFCanvas:
    """Generates standard publication vector PDF files using Type 1 Times-Roman font and ExtGState alpha."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.stream_ops: List[str] = []
        # Pre-register opaque and translucent ExtGState resources
        self._extgstates: Dict[float, str] = {1.0: "GS0", 0.20: "GS1"}

    def _y(self, y_svg: float) -> float:
        """Converts SVG top-down Y coordinate to PDF bottom-up Y coordinate."""
        return float(self.height) - float(y_svg)

    def _get_gs_name(self, alpha: float) -> str:
        a = round(max(0.0, min(1.0, float(alpha))), 2)
        if a not in self._extgstates:
            self._extgstates[a] = f"GS{len(self._extgstates)}"
        return self._extgstates[a]

    def set_stroke_color(self, hex_code: str) -> None:
        r, g, b = hex_to_pdf_rgb(hex_code)
        self.stream_ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG")

    def set_fill_color(self, hex_code: str) -> None:
        r, g, b = hex_to_pdf_rgb(hex_code)
        self.stream_ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg")

    def set_line_width(self, width: float) -> None:
        self.stream_ops.append(f"{width:.2f} w")

    def draw_line(self, x0: float, y0: float, x1: float, y1: float, dashed: bool = False) -> None:
        py0 = self._y(y0)
        py1 = self._y(y1)
        if dashed:
            self.stream_ops.append(f"q [4 4] 0 d {x0:.2f} {py0:.2f} m {x1:.2f} {py1:.2f} l S Q")
        else:
            self.stream_ops.append(f"{x0:.2f} {py0:.2f} m {x1:.2f} {py1:.2f} l S")

    def draw_rect(
        self, x: float, y: float, w: float, h: float, fill: bool = True, stroke: bool = False, alpha: float = 1.0
    ) -> None:
        py = self._y(y + h)
        op = "b" if (fill and stroke) else ("f" if fill else "S")
        if alpha < 1.0:
            gs = self._get_gs_name(alpha)
            self.stream_ops.append(f"q /{gs} gs {x:.2f} {py:.2f} {w:.2f} {h:.2f} re {op} Q")
        else:
            self.stream_ops.append(f"{x:.2f} {py:.2f} {w:.2f} {h:.2f} re {op}")

    def draw_polygon(
        self, points: List[Tuple[float, float]], fill: bool = True, stroke: bool = False, alpha: float = 1.0
    ) -> None:
        if len(points) < 3:
            return
        p0 = points[0]
        ops = [f"{p0[0]:.2f} {self._y(p0[1]):.2f} m"]
        for p in points[1:]:
            ops.append(f"{p[0]:.2f} {self._y(p[1]):.2f} l")
        ops.append("h")
        op = "b" if (fill and stroke) else ("f" if fill else "S")
        ops.append(op)
        path_cmd = " ".join(ops)
        if alpha < 1.0:
            gs = self._get_gs_name(alpha)
            self.stream_ops.append(f"q /{gs} gs {path_cmd} Q")
        else:
            self.stream_ops.append(path_cmd)

    def draw_circle(self, cx: float, cy: float, radius: float, fill: bool = True, stroke: bool = True) -> None:
        k = 0.5522847498 * radius
        pcy = self._y(cy)
        x0, y0 = cx - radius, pcy
        x1, y1 = cx, pcy + radius
        x2, y2 = cx + radius, pcy
        x3, y3 = cx, pcy - radius
        ops = [
            f"{x0:.2f} {y0:.2f} m",
            f"{x0:.2f} {y0 + k:.2f} {x1 - k:.2f} {y1:.2f} {x1:.2f} {y1:.2f} c",
            f"{x1 + k:.2f} {y1:.2f} {x2:.2f} {y2 + k:.2f} {x2:.2f} {y2:.2f} c",
            f"{x2:.2f} {y2 - k:.2f} {x3 + k:.2f} {y3:.2f} {x3:.2f} {y3:.2f} c",
            f"{x3 - k:.2f} {y3:.2f} {x0:.2f} {y0 - k:.2f} {x0:.2f} {y0:.2f} c",
            "h",
            "b" if (fill and stroke) else ("f" if fill else "S"),
        ]
        self.stream_ops.append(" ".join(ops))

    def draw_text(
        self, x: float, y: float, text: str, font_size: float = 10.0, align: str = "left", rotation: float = 0.0
    ) -> None:
        ascii_text = _normalize_text_ascii(text)
        pdf_text = (
            ascii_text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        align_norm = align.lower()
        if align_norm == "start":
            align_norm = "left"
        elif align_norm == "middle":
            align_norm = "center"
        elif align_norm == "end":
            align_norm = "right"

        char_w = font_size * 0.52
        text_w = len(ascii_text) * char_w

        if round(rotation) == -90:
            py = self._y(y)
            if align_norm == "center":
                f = py - text_w / 2.0
            elif align_norm == "right":
                f = py - text_w
            else:
                f = py
            e = x + (font_size * 0.3)
            self.stream_ops.append(
                f"BT /F1 {font_size:.1f} Tf 0 1 -1 0 {e:.2f} {f:.2f} Tm ({pdf_text}) Tj ET"
            )
        else:
            tx = x
            if align_norm == "center":
                tx -= text_w / 2.0
            elif align_norm == "right":
                tx -= text_w
            py = self._y(y) - (font_size * 0.3)
            self.stream_ops.append(
                f"BT /F1 {font_size:.1f} Tf {tx:.2f} {py:.2f} Td ({pdf_text}) Tj ET"
            )

    def to_pdf_bytes(self) -> bytes:
        """Constructs an uncompressed, compliant PDF 1.4 document with ExtGState resources."""
        stream_content = "\n".join(self.stream_ops).encode("latin-1", errors="replace")
        stream_len = len(stream_content)

        gs_entries = " ".join(
            f"/{name} << /Type /ExtGState /ca {alpha:.2f} /CA {alpha:.2f} >>"
            for alpha, name in sorted(self._extgstates.items(), key=lambda kv: kv[1])
        )
        resources = (
            f"<< /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >> >> "
            f"/ExtGState << {gs_entries} >> >>"
        )

        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width} {self.height}] /Contents 4 0 R /Resources {resources} >>".encode("latin-1"),
            b"<< /Length " + str(stream_len).encode("ascii") + b" >>\nstream\n" + stream_content + b"\nendstream",
        ]

        pdf = bytearray(b"%PDF-1.4\n")
        offsets = []
        for i, obj in enumerate(objects, 1):
            offsets.append(len(pdf))
            pdf.extend(f"{i} 0 obj\n".encode("ascii"))
            pdf.extend(obj)
            pdf.extend(b"\nendobj\n")

        xref_pos = len(pdf)
        pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets:
            pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        pdf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
        return bytes(pdf)


# -----------------------------------------------------------------------------
# Base Plotting Canvas (SVG + PDF + PNG Multi-Format Driver)
# -----------------------------------------------------------------------------

class PublicationPlot:
    """Multi-format vector and raster publication plot builder."""

    def __init__(self, title: str, width: int = 720, height: int = 480) -> None:
        self.title = title
        self.width = width
        self.height = height

        self.margin_left = 90
        self.margin_right = 40
        self.margin_top = 60
        self.margin_bottom = 75

        self.plot_x = self.margin_left
        self.plot_y = self.margin_top
        self.plot_w = self.width - self.margin_left - self.margin_right
        self.plot_h = self.height - self.margin_top - self.margin_bottom

        self.svg_elements: List[str] = []
        self.pdf_canvas = PDFCanvas(width, height)
        self.raster = RasterCanvas(width, height, bg_color="#FFFFFF")

        self.pdf_canvas.set_fill_color("#FFFFFF")
        self.pdf_canvas.draw_rect(0, 0, width, height, fill=True, stroke=False)

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        font_size: float = 12.0,
        color: str = PALETTE["black"],
        align: str = "left",
        bold: bool = False,
        rotation: float = 0.0,
    ) -> None:
        align_l = align.lower()
        if align_l in ("left", "start"):
            anchor = "start"
        elif align_l in ("center", "middle"):
            anchor = "middle"
        else:
            anchor = "end"
        weight = "bold" if bold else "normal"
        svg_text = (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&apos;")
        )
        rot_attr = f' transform="rotate({rotation:.0f}, {x:.1f}, {y:.1f})"' if abs(rotation) > 1e-6 else ""
        self.svg_elements.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="Times New Roman, serif" font-size="{font_size:.1f}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{rot_attr}>{svg_text}</text>'
        )
        self.pdf_canvas.set_fill_color(color)
        self.pdf_canvas.draw_text(x, y, text, font_size=font_size, align=align, rotation=rotation)
        self.raster.draw_text(x, y, text, font_size=font_size, color_hex=color, align=align, bold=bold, rotation=rotation)

    def draw_line(
        self, x0: float, y0: float, x1: float, y1: float, color: str, width: float = 1.5, dashed: bool = False
    ) -> None:
        dash_attr = ' stroke-dasharray="4,4"' if dashed else ""
        self.svg_elements.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="{width:.1f}"{dash_attr} stroke-linecap="round"/>'
        )
        self.pdf_canvas.set_stroke_color(color)
        self.pdf_canvas.set_line_width(width)
        self.pdf_canvas.draw_line(x0, y0, x1, y1, dashed=dashed)
        self.raster.draw_line(int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)), color, width=max(1, int(round(width))), dashed=dashed)

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_color: str,
        stroke_color: Optional[str] = None,
        stroke_width: float = 1.0,
    ) -> None:
        stroke_attr = f' stroke="{stroke_color}" stroke-width="{stroke_width:.1f}"' if stroke_color else ""
        self.svg_elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill_color}"{stroke_attr}/>'
        )
        self.pdf_canvas.set_fill_color(fill_color)
        if stroke_color:
            self.pdf_canvas.set_stroke_color(stroke_color)
            self.pdf_canvas.set_line_width(stroke_width)
            self.pdf_canvas.draw_rect(x, y, w, h, fill=True, stroke=True)
        else:
            self.pdf_canvas.draw_rect(x, y, w, h, fill=True, stroke=False)
        self.raster.draw_rect(int(round(x)), int(round(y)), max(0, int(round(w))), max(0, int(round(h))), fill_color, fill=True)

    def draw_marker(self, cx: float, cy: float, color: str, radius: float = 4.5) -> None:
        self.svg_elements.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
        )
        self.pdf_canvas.set_fill_color(color)
        self.pdf_canvas.set_stroke_color("#FFFFFF")
        self.pdf_canvas.set_line_width(1.5)
        self.pdf_canvas.draw_circle(cx, cy, radius, fill=True, stroke=True)
        self.raster.draw_circle(int(round(cx)), int(round(cy)), max(1, int(round(radius))), color, stroke_color="#FFFFFF")

    def draw_error_bar(self, cx: float, y_low: float, y_high: float, color: str, cap_width: float = 4.0) -> None:
        self.draw_line(cx, y_low, cx, y_high, color, width=1.5)
        self.draw_line(cx - cap_width, y_low, cx + cap_width, y_low, color, width=1.5)
        self.draw_line(cx - cap_width, y_high, cx + cap_width, y_high, color, width=1.5)

    def draw_shaded_band(self, points: List[Tuple[float, float]], color: str, alpha: float = 0.20) -> None:
        svg_pts = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in points)
        self.svg_elements.append(
            f'<polygon points="{svg_pts}" fill="{color}" fill-opacity="{alpha:.2f}" stroke="none"/>'
        )
        self.pdf_canvas.set_fill_color(color)
        self.pdf_canvas.draw_polygon(points, fill=True, stroke=False, alpha=alpha)
        r_pts = [(int(round(p[0])), int(round(p[1]))) for p in points]
        self.raster.draw_filled_polygon(r_pts, color, alpha=alpha)

    def draw_axes_and_grid(
        self,
        x_label: str,
        y_label: str,
        x_ticks: List[Tuple[float, str]],
        y_ticks: List[Tuple[float, str]],
    ) -> None:
        # Title
        self.draw_text(self.width / 2.0, 32, self.title, font_size=15.0, color=PALETTE["black"], align="center", bold=True)

        # Plot bounding box / axes
        self.draw_rect(self.plot_x, self.plot_y, self.plot_w, self.plot_h, fill_color="#FAFAFA", stroke_color=PALETTE["light_gray"], stroke_width=1.0)

        # Horizontal grid lines & Y-ticks
        for y_coord, label in y_ticks:
            if self.plot_y - 1e-6 <= y_coord <= self.plot_y + self.plot_h + 1e-6:
                self.draw_line(self.plot_x, y_coord, self.plot_x + self.plot_w, y_coord, color="#EAEAEA", width=1.0, dashed=True)
                self.draw_line(self.plot_x - 5, y_coord, self.plot_x, y_coord, color=PALETTE["dark_gray"], width=1.2)
                self.draw_text(self.plot_x - 10, y_coord + 4, label, font_size=10.0, color=PALETTE["dark_gray"], align="right")

        # Vertical grid lines & X-ticks
        for x_coord, label in x_ticks:
            if self.plot_x - 1e-6 <= x_coord <= self.plot_x + self.plot_w + 1e-6:
                self.draw_line(x_coord, self.plot_y, x_coord, self.plot_y + self.plot_h, color="#EAEAEA", width=1.0, dashed=True)
                self.draw_line(x_coord, self.plot_y + self.plot_h, x_coord, self.plot_y + self.plot_h + 5, color=PALETTE["dark_gray"], width=1.2)
                self.draw_text(x_coord, self.plot_y + self.plot_h + 20, label, font_size=10.0, color=PALETTE["dark_gray"], align="center")

        # Axes labels
        self.draw_text(self.plot_x + self.plot_w / 2.0, self.plot_y + self.plot_h + 46, x_label, font_size=12.0, color=PALETTE["black"], align="center", bold=True)
        # Rotated vertical Y-axis label (-90 deg) in left margin
        self.draw_text(24.0, self.plot_y + self.plot_h / 2.0, y_label, font_size=12.0, color=PALETTE["black"], align="center", bold=True, rotation=-90.0)

    def draw_legend(self, x: float, y: float, items: List[Tuple[str, str, str]], box_w: float = 240.0) -> None:
        """Draws a multi-entry legend box. Items format: (label, color, style)."""
        box_h = 22 + len(items) * 20
        self.draw_rect(x, y, box_w, box_h, fill_color="#FFFFFF", stroke_color="#CCCCCC", stroke_width=1.0)
        for i, (label, color, style) in enumerate(items):
            iy = y + 18 + i * 20
            if style == "line":
                self.draw_line(x + 12, iy - 4, x + 36, iy - 4, color=color, width=2.5)
            elif style == "dashed":
                self.draw_line(x + 12, iy - 4, x + 36, iy - 4, color=color, width=2.0, dashed=True)
            elif style == "bar":
                self.draw_rect(x + 14, iy - 10, 18, 12, fill_color=color)
            elif style == "marker":
                self.draw_line(x + 12, iy - 4, x + 36, iy - 4, color=color, width=1.5)
                self.draw_marker(x + 24, iy - 4, color=color, radius=4.0)
            self.draw_text(x + 46, iy, label, font_size=10.0, color=PALETTE["black"])

    def save(self, base_path_no_ext: str) -> Tuple[str, str, str]:
        """Saves current plot in SVG, PDF, and PNG formats."""
        svg_path = f"{base_path_no_ext}.svg"
        pdf_path = f"{base_path_no_ext}.pdf"
        png_path = f"{base_path_no_ext}.png"

        svg_header = f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}">\n'
        svg_style = '<style>text { font-family: "Times New Roman", Times, serif; }</style>\n'
        svg_content = svg_header + svg_style + "\n".join(self.svg_elements) + "\n</svg>\n"
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_content)

        with open(pdf_path, "wb") as f:
            f.write(self.pdf_canvas.to_pdf_bytes())

        with open(png_path, "wb") as f:
            f.write(self.raster.to_png_bytes())

        return svg_path, pdf_path, png_path


# -----------------------------------------------------------------------------
# Figure 1: Brute Force Runtime Scaling (Semi-Log Scale)
# -----------------------------------------------------------------------------

def plot_fig1_bruteforce(data: Dict[str, Any], output_base: str) -> None:
    bench = data["benchmarks"]["bruteforce_scaling"]
    meas = bench["measurements"]
    fit = bench["curve_fit"]

    plot = PublicationPlot(
        title="Empirical Runtime Scaling: Brute-Force Oracle vs. Exponential Fit",
        width=740,
        height=480,
    )

    n_vals = [float(m["parameter_value"]) for m in meas]
    mean_ms = [float(m["mean_ms"]) for m in meas]
    std_ms = [float(m.get("std_ms", 0.0)) for m in meas]

    a = float(fit["parameters"]["a"])
    k = float(fit["parameters"]["k"])

    min_n = min(n_vals)
    max_n = max(n_vals)
    span_n = max_n - min_n
    x_min = min_n - max(1.0, span_n * 0.08)
    x_max = max_n + max(1.0, span_n * 0.08)

    y_candidates = []
    for y_v, s_v in zip(mean_ms, std_ms):
        y_candidates.append(max(1e-4, y_v))
        y_candidates.append(max(1e-4, y_v - s_v))
        y_candidates.append(max(1e-4, y_v + s_v))
    for nx in (min_n, max_n):
        fit_y = a * (2.0 ** (k * nx))
        if math.isfinite(fit_y) and fit_y > 0.0:
            y_candidates.append(max(1e-4, fit_y))

    raw_y_min_log = math.log10(min(y_candidates)) - 0.3
    raw_y_max_log = math.log10(max(y_candidates)) + 0.3
    if raw_y_max_log - raw_y_min_log < 2.0:
        mid = 0.5 * (raw_y_min_log + raw_y_max_log)
        raw_y_min_log = mid - 1.0
        raw_y_max_log = mid + 1.0
    y_min_log = math.floor(raw_y_min_log)
    y_max_log = max(y_min_log + 2.0, math.ceil(raw_y_max_log))

    def map_x(x: float) -> float:
        return plot.plot_x + (x - x_min) / (x_max - x_min) * plot.plot_w

    def map_y(y: float) -> float:
        y_safe = max(10.0 ** y_min_log, min(10.0 ** y_max_log, max(1e-6, y)))
        y_log = math.log10(y_safe)
        norm = (y_log - y_min_log) / (y_max_log - y_min_log)
        return plot.plot_y + plot.plot_h - (norm * plot.plot_h)

    if len(n_vals) <= 9:
        tick_ns = n_vals
    else:
        step = max(1, len(n_vals) // 8)
        tick_ns = n_vals[::step]
        if n_vals[-1] not in tick_ns:
            tick_ns.append(n_vals[-1])
    x_ticks = [(map_x(n), f"n={int(n)}") for n in tick_ns]

    y_ticks: List[Tuple[float, str]] = []
    for exp in range(int(math.floor(y_min_log)), int(math.ceil(y_max_log)) + 1):
        val = 10.0 ** exp
        y_ticks.append((map_y(val), _format_time_ms(val)))

    plot.draw_axes_and_grid(
        x_label="Instance Size n (Number of Items)",
        y_label="Execution Time (ms, log-scale)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    # Overlaid fit curve across observed [min_n, max_n]
    fit_pts: List[Tuple[float, float]] = []
    steps = 160
    for step in range(steps):
        nx = min_n + (step * span_n / (steps - 1)) if span_n > 0 else min_n
        ny = a * (2.0 ** (k * nx))
        if math.isfinite(ny):
            fit_pts.append((map_x(nx), map_y(ny)))

    for i in range(len(fit_pts) - 1):
        plot.draw_line(fit_pts[i][0], fit_pts[i][1], fit_pts[i + 1][0], fit_pts[i + 1][1], color=PALETTE["vermilion"], width=2.5)

    for n, y_val, s_val in zip(n_vals, mean_ms, std_ms):
        cx = map_x(n)
        cy = map_y(y_val)
        y_low = map_y(max(1e-6, y_val - s_val))
        y_high = map_y(y_val + s_val)
        plot.draw_error_bar(cx, y_high, y_low, color=PALETTE["blue"])
        plot.draw_marker(cx, cy, color=PALETTE["blue"], radius=5.0)

    box_x = plot.plot_x + 25
    box_y = plot.plot_y + 20
    exp_val = fit.get("empirical_exponent", k)
    plot.draw_rect(box_x, box_y, 240, 80, fill_color="#FFFFFF", stroke_color="#CCCCCC", stroke_width=1.0)
    plot.draw_text(box_x + 12, box_y + 20, "Non-Linear Exponential Model Fit:", font_size=10.5, bold=True)
    plot.draw_text(box_x + 12, box_y + 38, f"T(n) = {a:.6f} * 2^({k:.4f} * n)", font_size=10.0, color=PALETTE["vermilion"])
    plot.draw_text(box_x + 12, box_y + 54, f"Empirical Exponent k: {exp_val:.4f}", font_size=10.0)
    plot.draw_text(box_x + 12, box_y + 70, f"R²: {fit['r_squared']:.4f} | RMSE: {fit['rmse']:.2f} ms", font_size=10.0, bold=True)

    plot.draw_legend(plot.plot_x + plot.plot_w - 255, plot.plot_y + plot.plot_h - 85, [
        ("Measured Oracle Runtime (μ ± σ)", PALETTE["blue"], "marker"),
        (f"Theoretical Fit: O(2^n) [k={k:.2f}]", PALETTE["vermilion"], "line"),
    ], box_w=245.0)

    plot.save(output_base)
    print(f"Generated Figure 1: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Figure 2: Runtime Scaling DP vs Modified Greedy (Log-Log Scale)
# -----------------------------------------------------------------------------

def plot_fig2_dp_greedy(data: Dict[str, Any], output_base: str) -> None:
    dp_section = data["benchmarks"]["dp_scaling_vs_n"]
    bench_dp = dp_section["measurements"]
    bench_greedy = data["benchmarks"]["greedy_scaling_vs_n"]["measurements"]
    bench_wis = data["benchmarks"]["wis_dp_scaling_vs_n"]["measurements"]
    fixed_cap = dp_section.get("fixed_capacity", 2000)

    plot = PublicationPlot(
        title="Asymptotic Scaling Regimes: Dynamic Programming vs. Modified Greedy",
        width=740,
        height=480,
    )

    all_series = bench_dp + bench_greedy + bench_wis
    all_x = [max(1.0, float(m["parameter_value"])) for m in all_series]
    all_y = [max(1e-4, float(m["mean_ms"])) for m in all_series]

    log_x_min = math.log10(min(all_x)) - 0.18
    log_x_max = math.log10(max(all_x)) + 0.18
    if log_x_max - log_x_min < 0.6:
        mid_x = 0.5 * (log_x_min + log_x_max)
        log_x_min, log_x_max = mid_x - 0.3, mid_x + 0.3

    log_y_min = math.log10(min(all_y)) - 0.25
    log_y_max = math.log10(max(all_y)) + 0.35
    if log_y_max - log_y_min < 1.5:
        mid_y = 0.5 * (log_y_min + log_y_max)
        log_y_min, log_y_max = mid_y - 0.75, mid_y + 0.75

    def map_x(x: float) -> float:
        norm = (math.log10(max(1.0, x)) - log_x_min) / (log_x_max - log_x_min)
        return plot.plot_x + norm * plot.plot_w

    def map_y(y: float) -> float:
        y_c = max(10.0 ** log_y_min, min(10.0 ** log_y_max, max(1e-5, y)))
        norm = (math.log10(y_c) - log_y_min) / (log_y_max - log_y_min)
        return plot.plot_y + plot.plot_h - norm * plot.plot_h

    sup_map = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷"}
    x_ticks: List[Tuple[float, str]] = []
    for exp in range(int(math.ceil(log_x_min)), int(math.floor(log_x_max)) + 1):
        val = 10.0 ** exp
        exp_str = "".join(sup_map.get(ch, ch) for ch in str(exp))
        x_ticks.append((map_x(val), f"10{exp_str}"))
    if len(x_ticks) < 2:
        uniq_x = sorted(set(all_x))
        x_ticks = [(map_x(xv), f"{int(xv)}") for xv in uniq_x[:6]]

    y_ticks: List[Tuple[float, str]] = []
    for exp in range(int(math.ceil(log_y_min)), int(math.floor(log_y_max)) + 1):
        val = 10.0 ** exp
        y_ticks.append((map_y(val), _format_time_ms(val)))
    if len(y_ticks) < 2:
        y_ticks = [
            (map_y(10.0 ** log_y_min), _format_time_ms(10.0 ** log_y_min)),
            (map_y(10.0 ** log_y_max), _format_time_ms(10.0 ** log_y_max)),
        ]

    plot.draw_axes_and_grid(
        x_label="Problem Dimension n (Number of VM Requests / Jobs)",
        y_label="Execution Time (ms, log-log scale)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    series_cfg = [
        (bench_dp, PALETTE["blue"]),
        (bench_greedy, PALETTE["vermilion"]),
        (bench_wis, PALETTE["green"]),
    ]
    for meas_list, color in series_cfg:
        pts = [(map_x(float(m["parameter_value"])), map_y(float(m["mean_ms"]))) for m in meas_list]
        for i in range(len(pts) - 1):
            plot.draw_line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color=color, width=2.2)
        for px, py in pts:
            plot.draw_marker(px, py, color=color, radius=4.5)

    # Dynamic O(n log n) theoretical reference slope anchored inside visible plot bounds
    ref_x0 = max(2.0, min(all_x) * 1.15)
    ref_x1 = max(ref_x0 * 1.5, max(all_x) * 0.75)
    greedy_y0 = max(1e-4, float(bench_greedy[0]["mean_ms"]))
    ref_y0 = max(10.0 ** (log_y_min + 0.15), greedy_y0 * 1.2)
    factor = (ref_x1 / ref_x0) * (math.log2(ref_x1) / max(1.0, math.log2(ref_x0)))
    ref_y1 = ref_y0 * factor
    max_vis_y = 10.0 ** (log_y_max - 0.15)
    if ref_y1 > max_vis_y and factor > 0:
        scale_down = max_vis_y / ref_y1
        ref_y0 *= scale_down
        ref_y1 = max_vis_y

    plot.draw_line(map_x(ref_x0), map_y(ref_y0), map_x(ref_x1), map_y(ref_y1), color="#888888", width=1.5, dashed=True)
    plot.draw_text(min(plot.plot_x + plot.plot_w - 85, map_x(ref_x1) + 6), map_y(ref_y1), "O(n log n) slope", font_size=9.5, color="#666666")

    plot.draw_legend(plot.plot_x + 20, plot.plot_y + 15, [
        (f"0/1 Knapsack DP (W={fixed_cap} fixed)", PALETTE["blue"], "marker"),
        ("Modified Greedy: O(n log n)", PALETTE["vermilion"], "marker"),
        ("WIS DP: O(n log n)", PALETTE["green"], "marker"),
        ("Theoretical Reference Slope", "#888888", "dashed"),
    ], box_w=250.0)

    plot.save(output_base)
    print(f"Generated Figure 2: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Figure 3: DP Scaling vs Capacity W (Linear Scale)
# -----------------------------------------------------------------------------

def plot_fig3_dp_vs_w(data: Dict[str, Any], output_base: str) -> None:
    bench = data["benchmarks"]["dp_scaling_vs_w"]
    meas = bench["measurements"]
    fit = bench["curve_fit"]
    fixed_n = bench.get("fixed_n", 500)

    plot = PublicationPlot(
        title=f"Pseudo-Polynomial Scaling: Knapsack DP Runtime vs. Capacity W (n={fixed_n})",
        width=740,
        height=480,
    )

    w_vals = [float(m["parameter_value"]) for m in meas]
    mean_ms = [float(m["mean_ms"]) for m in meas]
    std_ms = [float(m.get("std_ms", 0.0)) for m in meas]
    c = float(fit["parameters"]["c"])

    max_w_obs = max(w_vals) if w_vals else 1000.0
    w_max = _nice_ceil(max_w_obs * 1.1, default=1000.0)
    max_y_obs = max([m + s for m, s in zip(mean_ms, std_ms)] + [c * max_w_obs, 0.0])
    y_max = _nice_ceil(max_y_obs * 1.15, default=1.0)

    def map_x(w: float) -> float:
        return plot.plot_x + (w / w_max) * plot.plot_w

    def map_y(y: float) -> float:
        return plot.plot_y + plot.plot_h - (min(y_max, max(0.0, y)) / y_max) * plot.plot_h

    x_ticks = [(map_x(w_max * i / 5.0), f"{int(round(w_max * i / 5.0)):,}") for i in range(6)]
    y_ticks = []
    for i in range(6):
        yv = y_max * i / 5.0
        lbl = f"{yv:.2f} ms" if y_max < 5.0 else f"{yv:g} ms"
        y_ticks.append((map_y(yv), lbl))

    plot.draw_axes_and_grid(
        x_label="Host Physical Resource Capacity W (Normalized Units)",
        y_label="Dynamic Programming Runtime (ms)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    fit_end_x = max_w_obs
    fit_end_y = c * fit_end_x
    plot.draw_line(map_x(0.0), map_y(0.0), map_x(fit_end_x), map_y(fit_end_y), color=PALETTE["vermilion"], width=2.5)

    for w, y_val, s_val in zip(w_vals, mean_ms, std_ms):
        cx = map_x(w)
        cy = map_y(y_val)
        plot.draw_error_bar(cx, map_y(y_val + s_val), map_y(max(0.0, y_val - s_val)), color=PALETTE["blue"])
        plot.draw_marker(cx, cy, color=PALETTE["blue"], radius=5.0)

    box_x = plot.plot_x + 25
    box_y = plot.plot_y + 20
    exp_val = fit.get("empirical_exponent", 1.0)
    plot.draw_rect(box_x, box_y, 235, 75, fill_color="#FFFFFF", stroke_color="#CCCCCC", stroke_width=1.0)
    plot.draw_text(box_x + 12, box_y + 20, "Linear Least-Squares Regression:", font_size=10.5, bold=True)
    plot.draw_text(box_x + 12, box_y + 36, f"T(W) = {c:.6f} * W", font_size=10.0, color=PALETTE["vermilion"])
    plot.draw_text(box_x + 12, box_y + 52, f"R² Goodness of Fit: {fit['r_squared']:.4f}", font_size=10.0, bold=True)
    plot.draw_text(box_x + 12, box_y + 68, f"RMSE: {fit['rmse']:.2f} ms | Exponent: {exp_val:.2f}", font_size=10.0)

    plot.draw_legend(plot.plot_x + plot.plot_w - 250, plot.plot_y + plot.plot_h - 90, [
        ("Measured DP Runtime (μ ± σ)", PALETTE["blue"], "marker"),
        (f"Linear Fit: T(W) ∝ c·W (R²={fit['r_squared']:.4f})", PALETTE["vermilion"], "line"),
    ], box_w=240.0)

    plot.save(output_base)
    print(f"Generated Figure 3: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Figure 4: Optimality Gap by Distribution (Grouped Bar Chart)
# -----------------------------------------------------------------------------

def plot_fig4_distributions(data: Dict[str, Any], output_base: str) -> None:
    bench = data["benchmarks"]["distribution_gap_sweep"]["distributions"]

    plot = PublicationPlot(
        title="Heuristic Optimality Gap (%) across Martello-Toth & Pisinger Distributions",
        width=740,
        height=480,
    )

    candidate_dists = [
        (["uncorrelated"], "Uncorrelated"),
        (["weakly-correlated", "weakly_correlated"], "Weakly Corr."),
        (["strongly-correlated", "strongly_correlated"], "Strongly Corr."),
        (["inverse-strongly-correlated", "inverse_strongly_correlated"], "Inv. Strong"),
        (["subset-sum", "subset_sum"], "Subset Sum"),
    ]

    labels: List[str] = []
    mod_gaps: List[float] = []
    mod_stds: List[float] = []
    dens_gaps: List[float] = []
    dens_stds: List[float] = []

    for aliases, label in candidate_dists:
        entry = _resolve_dist(bench, aliases)
        if entry is not None:
            labels.append(label)
            mod_gaps.append(float(entry["modified_greedy_gap_pct"]["mean"]))
            mod_stds.append(float(entry["modified_greedy_gap_pct"]["std"]))
            dens_gaps.append(float(entry["density_greedy_gap_pct"]["mean"]))
            dens_stds.append(float(entry["density_greedy_gap_pct"]["std"]))

    if not labels:
        raise ValueError("No valid distributions found in distribution_gap_sweep.")

    max_y_obs = max(
        [g + s for g, s in zip(mod_gaps + dens_gaps, mod_stds + dens_stds)] + [0.0]
    )
    y_max = _nice_ceil(max_y_obs * 1.18, default=1.0)

    def map_y(g: float) -> float:
        return plot.plot_y + plot.plot_h - (min(y_max, max(0.0, g)) / y_max) * plot.plot_h

    y_ticks = []
    for i in range(6):
        yv = y_max * i / 5.0
        lbl = f"{yv:.2f}%" if y_max < 2.0 else f"{yv:.1f}%"
        y_ticks.append((map_y(yv), lbl))

    group_width = plot.plot_w / len(labels)
    bar_width = min(28.0, group_width * 0.34)
    x_ticks = [
        (plot.plot_x + idx * group_width + group_width / 2.0, name)
        for idx, name in enumerate(labels)
    ]

    plot.draw_axes_and_grid(
        x_label="Workload Correlation Distribution Architecture",
        y_label="Relative Optimality Gap (% from Optimal Allocation)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    for idx in range(len(labels)):
        center_x = plot.plot_x + idx * group_width + group_width / 2.0
        bx_mod = center_x - bar_width - 3.0
        bx_dens = center_x + 3.0

        g_mod = mod_gaps[idx]
        h_mod = min(plot.plot_h, (g_mod / y_max) * plot.plot_h)
        by_mod = plot.plot_y + plot.plot_h - h_mod
        plot.draw_rect(bx_mod, by_mod, bar_width, h_mod, fill_color=PALETTE["blue"], stroke_color=PALETTE["dark_gray"])
        plot.draw_error_bar(bx_mod + bar_width / 2.0, map_y(g_mod + mod_stds[idx]), map_y(max(0.0, g_mod - mod_stds[idx])), color=PALETTE["dark_gray"])

        g_dens = dens_gaps[idx]
        h_dens = min(plot.plot_h, (g_dens / y_max) * plot.plot_h)
        by_dens = plot.plot_y + plot.plot_h - h_dens
        plot.draw_rect(bx_dens, by_dens, bar_width, h_dens, fill_color=PALETTE["vermilion"], stroke_color=PALETTE["dark_gray"])
        plot.draw_error_bar(bx_dens + bar_width / 2.0, map_y(g_dens + dens_stds[idx]), map_y(max(0.0, g_dens - dens_stds[idx])), color=PALETTE["dark_gray"])

        plot.draw_text(bx_mod + bar_width / 2.0, max(plot.plot_y + 14, by_mod - 10), f"{g_mod:.2f}%", font_size=9.0, align="center")
        plot.draw_text(bx_dens + bar_width / 2.0, max(plot.plot_y + 14, by_dens - 10), f"{g_dens:.2f}%", font_size=9.0, align="center")

    plot.draw_legend(plot.plot_x + plot.plot_w - 255, plot.plot_y + 15, [
        ("Modified Greedy (2-Approximation)", PALETTE["blue"], "bar"),
        ("Pure Value-Density Greedy", PALETTE["vermilion"], "bar"),
    ], box_w=245.0)

    plot.save(output_base)
    print(f"Generated Figure 4: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Figure 5: Capacity Scaling vs Alpha (Error Band Plots)
# -----------------------------------------------------------------------------

def plot_fig5_capacity_alpha(data: Dict[str, Any], output_base: str) -> None:
    bench = data["benchmarks"]["capacity_alpha_sweep"]
    alphas = [float(a) for a in bench["alphas"]]
    alpha_data = bench["data"]

    plot = PublicationPlot(
        title="Greedy Optimality Gap Sensitivity vs. Host Capacity Ratio α",
        width=740,
        height=480,
    )

    candidate_series = [
        (["strongly-correlated", "strongly_correlated"], PALETTE["vermilion"], "Strongly Correlated"),
        (["inverse-strongly-correlated", "inverse_strongly_correlated"], PALETTE["orange"], "Inverse Strongly Correlated"),
        (["weakly-correlated", "weakly_correlated"], PALETTE["blue"], "Weakly Correlated"),
        (["uncorrelated"], PALETTE["green"], "Uncorrelated"),
        (["subset-sum", "subset_sum"], PALETTE["purple"], "Subset Sum"),
    ]

    resolved_series: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    max_y_obs = 0.0
    for aliases, color, label in candidate_series:
        records = _resolve_dist(alpha_data, aliases)
        if records:
            resolved_series.append((label, color, records))
            for r in records:
                max_y_obs = max(max_y_obs, float(r["mean_gap_pct"]) + float(r.get("std_gap_pct", 0.0)))

    y_max = _nice_ceil(max_y_obs * 1.18, default=1.0)
    min_a = min(alphas) if alphas else 0.2
    max_a = max(alphas) if alphas else 0.8
    span_a = max_a - min_a
    pad_a = span_a * 0.08 if span_a > 1e-9 else 0.1
    alpha_min = min_a - pad_a
    alpha_max = max_a + pad_a

    def map_x(a: float) -> float:
        return plot.plot_x + (a - alpha_min) / (alpha_max - alpha_min) * plot.plot_w

    def map_y(y: float) -> float:
        return plot.plot_y + plot.plot_h - (min(y_max, max(0.0, y)) / y_max) * plot.plot_h

    x_ticks = [(map_x(a), f"α={a:g}") for a in alphas]
    y_ticks = []
    for i in range(6):
        yv = y_max * i / 5.0
        lbl = f"{yv:.2f}%" if y_max < 2.0 else f"{yv:.1f}%"
        y_ticks.append((map_y(yv), lbl))

    plot.draw_axes_and_grid(
        x_label="Host Provisioning Capacity Ratio α = W / Σ w_i",
        y_label="Relative Optimality Gap (% from Optimal Allocation)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    legend_items: List[Tuple[str, str, str]] = []
    for label, color, records in resolved_series:
        pts_mean = [(map_x(float(r["alpha"])), map_y(float(r["mean_gap_pct"]))) for r in records]
        pts_upper = [(map_x(float(r["alpha"])), map_y(float(r["mean_gap_pct"]) + float(r.get("std_gap_pct", 0.0)))) for r in records]
        pts_lower = [(map_x(float(r["alpha"])), map_y(max(0.0, float(r["mean_gap_pct"]) - float(r.get("std_gap_pct", 0.0))))) for r in records]

        poly = pts_upper + list(reversed(pts_lower))
        plot.draw_shaded_band(poly, color=color, alpha=0.15)

        for i in range(len(pts_mean) - 1):
            plot.draw_line(pts_mean[i][0], pts_mean[i][1], pts_mean[i + 1][0], pts_mean[i + 1][1], color=color, width=2.0)

        for pt in pts_mean:
            plot.draw_marker(pt[0], pt[1], color=color, radius=4.0)

        legend_items.append((label, color, "marker"))

    plot.draw_legend(plot.plot_x + plot.plot_w - 235, plot.plot_y + 15, legend_items, box_w=225.0)

    plot.save(output_base)
    print(f"Generated Figure 5: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Figure 6: Pareto Efficiency Frontier (Runtime vs Quality)
# -----------------------------------------------------------------------------

def plot_fig6_pareto_frontier(data: Dict[str, Any], output_base: str) -> None:
    bench = data["benchmarks"]["pareto_sweep"]
    points = bench["points"]

    plot = PublicationPlot(
        title="Pareto Efficiency Frontier: Dispatch Latency vs. Allocation Optimality",
        width=740,
        height=480,
    )

    runtimes = [max(1e-4, float(p["runtime_ms"])) for p in points]
    gaps = [max(0.0, float(p["optimality_gap_pct"])) for p in points]

    log_x_min = math.log10(min(runtimes)) - 0.35
    log_x_max = math.log10(max(runtimes)) + 0.45
    if log_x_max - log_x_min < 1.2:
        mid_x = 0.5 * (log_x_min + log_x_max)
        log_x_min, log_x_max = mid_x - 0.6, mid_x + 0.6

    y_max = _nice_ceil(max(gaps + [0.0]) * 1.25, default=1.0)

    def map_x(t: float) -> float:
        t_c = max(10.0 ** log_x_min, min(10.0 ** log_x_max, max(1e-5, t)))
        norm = (math.log10(t_c) - log_x_min) / (log_x_max - log_x_min)
        return plot.plot_x + norm * plot.plot_w

    def map_y(g: float) -> float:
        return plot.plot_y + plot.plot_h - (min(y_max, max(0.0, g)) / y_max) * plot.plot_h

    x_ticks: List[Tuple[float, str]] = []
    for exp in range(int(math.floor(log_x_min)), int(math.ceil(log_x_max)) + 1):
        val = 10.0 ** exp
        if log_x_min <= exp <= log_x_max:
            x_ticks.append((map_x(val), _format_time_ms(val)))
    if len(x_ticks) < 2:
        x_ticks = [
            (map_x(min(runtimes)), _format_time_ms(min(runtimes))),
            (map_x(max(runtimes)), _format_time_ms(max(runtimes))),
        ]

    y_ticks = []
    for i in range(6):
        yv = y_max * i / 5.0
        lbl = f"{yv:.2f}%" if y_max < 2.0 else f"{yv:.1f}%"
        y_ticks.append((map_y(yv), lbl))

    plot.draw_axes_and_grid(
        x_label="Solver Decision Latency (ms, log-scale)",
        y_label="Relative Optimality Gap (% from Optimal Allocation)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    sorted_pts = sorted(points, key=lambda p: float(p["runtime_ms"]))
    frontier_pts = [
        (map_x(float(p["runtime_ms"])), map_y(float(p["optimality_gap_pct"])))
        for p in sorted_pts
        if "Upper Bound" not in p["algorithm"]
    ]
    for i in range(len(frontier_pts) - 1):
        plot.draw_line(frontier_pts[i][0], frontier_pts[i][1], frontier_pts[i + 1][0], frontier_pts[i + 1][1], color="#AAAAAA", width=1.5, dashed=True)

    point_styles = {
        "Fractional LP (Upper Bound)": (PALETTE["purple"], "square"),
        "Modified Greedy": (PALETTE["vermilion"], "circle"),
        "Density Greedy": (PALETTE["orange"], "circle"),
        "Value Greedy": (PALETTE["yellow"], "circle"),
        "Weight Greedy": (PALETTE["sky_blue"], "circle"),
        "FPTAS (eps=0.1)": (PALETTE["green"], "circle"),
        "Branch & Bound": (PALETTE["dark_gray"], "circle"),
        "0/1 Knapsack DP (1D)": (PALETTE["blue"], "circle"),
        "0/1 Knapsack DP (2D)": (PALETTE["sky_blue"], "circle"),
    }

    for idx, p in enumerate(sorted_pts):
        algo = p["algorithm"]
        rt = float(p["runtime_ms"])
        cx = map_x(rt)
        cy = map_y(float(p["optimality_gap_pct"]))
        color, _ = point_styles.get(algo, (PALETTE["black"], "circle"))
        plot.draw_marker(cx, cy, color=color, radius=5.5)

        if cx > plot.plot_x + plot.plot_w * 0.62:
            align = "right"
            offset_x = -9.0
        else:
            align = "left"
            offset_x = 9.0

        # Stagger vertical label offsets to minimize overlap in dense clusters
        if cy > plot.plot_y + plot.plot_h - 35:
            offset_y = -12.0 - (idx % 3) * 13.0
        elif cy < plot.plot_y + 40:
            offset_y = 14.0 + (idx % 2) * 13.0
        else:
            offset_y = -10.0 if idx % 2 == 0 else 14.0

        plot.draw_text(
            cx + offset_x,
            cy + offset_y,
            f"{algo} ({rt:.2f} ms)",
            font_size=9.0,
            color=PALETTE["black"],
            align=align,
            bold=True,
        )

    # Dynamic Callout computed from actual Pareto points
    mg_pt = next((p for p in points if p["algorithm"] == "Modified Greedy"), sorted_pts[0])
    dp_pt = next(
        (p for p in points if "DP (1D)" in p["algorithm"]),
        next((p for p in points if "DP" in p["algorithm"]), sorted_pts[-1]),
    )
    mg_ms = max(1e-4, float(mg_pt["runtime_ms"]))
    dp_ms = max(1e-4, float(dp_pt["runtime_ms"]))
    mg_gap = float(mg_pt["optimality_gap_pct"])
    speedup = dp_ms / mg_ms
    speedup_str = f"~{speedup:.0f}x" if speedup >= 10.0 else f"~{speedup:.1f}x"

    box_x = plot.plot_x + plot.plot_w - 280
    box_y = plot.plot_y + 20
    plot.draw_rect(box_x, box_y, 260, 85, fill_color="#FFFFFF", stroke_color="#CCCCCC", stroke_width=1.0)
    plot.draw_text(box_x + 12, box_y + 20, "Pareto Efficiency Frontier Takeaway:", font_size=10.0, bold=True)
    plot.draw_text(box_x + 12, box_y + 38, f"Modified Greedy delivers {speedup_str}", font_size=9.5, color=PALETTE["vermilion"], bold=True)
    plot.draw_text(box_x + 12, box_y + 54, f"latency reduction ({mg_ms:.2f} ms vs {dp_ms:.2f} ms)", font_size=9.5)
    plot.draw_text(box_x + 12, box_y + 70, f"with optimality gap {mg_gap:.2f}%", font_size=9.5, color=PALETTE["blue"], bold=True)

    plot.save(output_base)
    print(f"Generated Figure 6: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Figure 7: Track B Greedy Heuristic Weight Capture & Match Rates
# -----------------------------------------------------------------------------

def plot_fig7_track_b_match_rates(summary_data: Dict[str, Any], output_base: str) -> None:
    tb_summary = summary_data["track_b_greedy_summary"]
    plot = PublicationPlot(
        title="Track B Interval Scheduling: Greedy Heuristic Weight Capture vs. Exact WIS DP",
        width=740,
        height=480,
    )

    workloads = [
        ("uniform", "Uniform"),
        ("bursty", "Bursty"),
        ("correlated", "Correlated"),
    ]
    available_wls = [(k, lbl) for k, lbl in workloads if k in tb_summary and tb_summary[k]]
    if not available_wls:
        raise ValueError("No workload data found in track_b_greedy_summary.")

    # Select largest common n across workloads
    common_sizes = set.intersection(*(set(tb_summary[k].keys()) for k, _ in available_wls))
    target_n_str = str(max(int(s) for s in common_sizes)) if common_sizes else next(iter(tb_summary[available_wls[0][0]].keys()))

    rule_meta = [
        ("eft", "EFT (Earliest Finish)", PALETTE["blue"]),
        ("est", "EST (Earliest Start)", PALETTE["sky_blue"]),
        ("sdf", "SDF (Shortest Duration)", PALETTE["green"]),
        ("mwf", "MWF (Max Weight First)", PALETTE["vermilion"]),
        ("density", "Density (Weight/Dur.)", PALETTE["orange"]),
    ]
    sample_wl = tb_summary[available_wls[0][0]][target_n_str]
    active_rules = [(r, lbl, col) for r, lbl, col in rule_meta if r in sample_wl]

    y_max = 105.0

    def map_y(pct: float) -> float:
        return plot.plot_y + plot.plot_h - (min(y_max, max(0.0, pct)) / y_max) * plot.plot_h

    y_ticks = [(map_y(float(y)), f"{y}%") for y in [0, 20, 40, 60, 80, 100]]
    group_width = plot.plot_w / len(available_wls)
    n_rules = max(1, len(active_rules))
    bar_width = min(28.0, (group_width * 0.72) / n_rules)
    gap_between = 3.0
    total_group_bar_w = n_rules * bar_width + (n_rules - 1) * gap_between

    x_ticks = [
        (plot.plot_x + idx * group_width + group_width / 2.0, f"{lbl} (n={target_n_str})")
        for idx, (_, lbl) in enumerate(available_wls)
    ]

    plot.draw_axes_and_grid(
        x_label="Track B Temporal Job Workload Pattern",
        y_label="Weight Capture (% of Optimal WIS DP)",
        x_ticks=x_ticks,
        y_ticks=y_ticks,
    )

    # Optimal 100% DP reference line
    plot.draw_line(plot.plot_x, map_y(100.0), plot.plot_x + plot.plot_w, map_y(100.0), color="#666666", width=1.5, dashed=True)

    best_rule_label = ""
    best_ratio_avg = -1.0
    for r, lbl, _ in active_rules:
        avg_r = sum(float(tb_summary[k][target_n_str][r]["mean_weight_ratio"]) for k, _ in available_wls) / len(available_wls)
        if avg_r > best_ratio_avg:
            best_ratio_avg = avg_r
            best_rule_label = lbl.split(" ")[0]

    for wl_idx, (wl_key, _) in enumerate(available_wls):
        center_x = plot.plot_x + wl_idx * group_width + group_width / 2.0
        start_bx = center_x - total_group_bar_w / 2.0
        wl_entry = tb_summary[wl_key][target_n_str]

        for r_idx, (r_key, _, color) in enumerate(active_rules):
            stats_r = wl_entry[r_key]
            pct = float(stats_r["mean_weight_ratio"]) * 100.0
            std_pct = float(stats_r.get("std_weight_ratio", 0.0)) * 100.0
            bx = start_bx + r_idx * (bar_width + gap_between)
            bh = min(plot.plot_h, (pct / y_max) * plot.plot_h)
            by = plot.plot_y + plot.plot_h - bh
            plot.draw_rect(bx, by, bar_width, bh, fill_color=color, stroke_color=PALETTE["dark_gray"])
            plot.draw_error_bar(bx + bar_width / 2.0, map_y(pct + std_pct), map_y(max(0.0, pct - std_pct)), color=PALETTE["dark_gray"], cap_width=3.0)
            plot.draw_text(bx + bar_width / 2.0, max(plot.plot_y + 14, by - 8), f"{pct:.0f}%", font_size=8.5, align="center")

    legend_items = [("Optimal WIS DP (100%)", "#666666", "dashed")]
    legend_items.extend((lbl, col, "bar") for _, lbl, col in active_rules)
    plot.draw_legend(plot.plot_x + plot.plot_w - 220, plot.plot_y + 12, legend_items, box_w=210.0)

    # Small summary callout on exact match rate decay
    small_n_str = str(min(int(s) for s in common_sizes)) if common_sizes else target_n_str
    best_key = next((r for r, lbl, _ in active_rules if lbl.startswith(best_rule_label)), active_rules[0][0])
    small_match = float(tb_summary[available_wls[0][0]][small_n_str][best_key]["exact_match_rate"]) * 100.0
    large_match = float(tb_summary[available_wls[0][0]][target_n_str][best_key]["exact_match_rate"]) * 100.0
    box_x = plot.plot_x + 16
    box_y = plot.plot_y + 12
    plot.draw_rect(box_x, box_y, 265, 58, fill_color="#FFFFFF", stroke_color="#CCCCCC", stroke_width=1.0)
    plot.draw_text(box_x + 10, box_y + 18, f"Top Heuristic: {best_rule_label} ({best_ratio_avg * 100:.1f}% mean capture)", font_size=9.5, bold=True)
    plot.draw_text(box_x + 10, box_y + 35, f"Exact match (n={small_n_str} -> n={target_n_str}): {small_match:.0f}% -> {large_match:.0f}%", font_size=9.0, color=PALETTE["vermilion"])
    plot.draw_text(box_x + 10, box_y + 50, "WIS DP strictly dominates all greedy rules.", font_size=9.0, color=PALETTE["blue"])

    plot.save(output_base)
    print(f"Generated Figure 7: {output_base}.[svg|pdf|png]")


# -----------------------------------------------------------------------------
# Top-Level Plot Generation Driver
# -----------------------------------------------------------------------------

def generate_all_plots(
    benchmark_json_path: str,
    output_dir: str,
    summary_json_path: Optional[str] = None,
) -> None:
    """Loads benchmark data (and optional summary statistics) and renders IEEE publication figures."""
    if not os.path.exists(benchmark_json_path):
        raise FileNotFoundError(f"Benchmark file not found: {benchmark_json_path}")

    with open(benchmark_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("  Rendering Publication Figures (300 DPI PNG, Vector PDF & SVG)")
    print("=" * 70)

    plot_fig1_bruteforce(data, os.path.join(output_dir, "fig1_runtime_scaling_bruteforce"))
    plot_fig2_dp_greedy(data, os.path.join(output_dir, "fig2_runtime_scaling_dp_greedy"))
    plot_fig3_dp_vs_w(data, os.path.join(output_dir, "fig3_dp_scaling_vs_W"))
    plot_fig4_distributions(data, os.path.join(output_dir, "fig4_optimality_gap_distributions"))
    plot_fig5_capacity_alpha(data, os.path.join(output_dir, "fig5_capacity_scaling_alpha"))
    plot_fig6_pareto_frontier(data, os.path.join(output_dir, "fig6_runtime_vs_quality_pareto"))

    resolved_summary = summary_json_path
    if resolved_summary is None:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate = os.path.join(project_root, "data", "experiments", "summary_statistics.json")
        if os.path.exists(candidate):
            resolved_summary = candidate
    elif not os.path.exists(resolved_summary):
        raise FileNotFoundError(f"Summary statistics file not found: {resolved_summary}")

    fig_count = 6
    if resolved_summary and os.path.exists(resolved_summary):
        with open(resolved_summary, "r", encoding="utf-8") as f:
            summary_data = json.load(f)
        if isinstance(summary_data, dict) and summary_data.get("track_b_greedy_summary"):
            plot_fig7_track_b_match_rates(
                summary_data, os.path.join(output_dir, "fig7_track_b_match_rates")
            )
            fig_count = 7

    print("=" * 70)
    print(f"  All {fig_count} Publication Figures Successfully Exported to: {output_dir}")
    print("=" * 70)


def main() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bench_json = os.path.join(project_root, "data", "benchmarks", "scaling_benchmarks.json")
    summary_json = os.path.join(project_root, "data", "experiments", "summary_statistics.json")
    fig_dir = os.path.join(project_root, "paper", "figures")
    generate_all_plots(
        bench_json,
        fig_dir,
        summary_json_path=summary_json if os.path.exists(summary_json) else None,
    )


if __name__ == "__main__":
    main()
