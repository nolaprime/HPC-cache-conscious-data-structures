"""
make_screenshots.py
--------------------
Generates presentation-quality "screenshot" images of (a) a source code
excerpt and (b) the benchmark console output, styled as editor/terminal
windows, for inclusion in the source-code documentation deliverable.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import ImageFormatter

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TITLEBAR_H = 34
PAD = 0
CORNER_R = 10
BG = (30, 31, 34)
DOT_COLORS = [(255, 95, 86), (255, 189, 46), (39, 201, 63)]


def _wrap_as_window(inner: Image.Image, title: str) -> Image.Image:
    w, h = inner.size
    total_h = h + TITLEBAR_H
    canvas = Image.new("RGB", (w, total_h), BG)
    draw = ImageDraw.Draw(canvas)

    # rounded rect for whole window (simple approximation: draw then mask corners)
    draw.rectangle([0, 0, w - 1, total_h - 1], fill=BG)

    # traffic-light dots
    dot_y = TITLEBAR_H // 2
    for i, color in enumerate(DOT_COLORS):
        cx = 20 + i * 22
        r = 6
        draw.ellipse([cx - r, dot_y - r, cx + r, dot_y + r], fill=color)

    # title text
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), title, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((w - tw) / 2, TITLEBAR_H / 2 - 8), title, fill=(210, 210, 210), font=font)

    canvas.paste(inner, (0, TITLEBAR_H))
    return canvas


def make_code_screenshot(code_path: Path, title: str, out_name: str,
                          start_line: int = 1, end_line: int | None = None) -> None:
    code = code_path.read_text().splitlines()
    if end_line is None:
        end_line = len(code)
    snippet = "\n".join(code[start_line - 1:end_line])

    formatter = ImageFormatter(
        style="monokai",
        font_size=16,
        line_numbers=True,
        line_number_start=start_line,
        image_pad=18,
        line_pad=4,
    )
    tmp_path = RESULTS / f"_tmp_{out_name}"
    highlight(snippet, PythonLexer(), formatter, outfile=str(tmp_path))
    inner = Image.open(tmp_path)
    window = _wrap_as_window(inner, title)
    out_path = RESULTS / out_name
    window.save(out_path)
    tmp_path.unlink()
    print(f"wrote {out_path}")


def make_terminal_screenshot(text_path: Path, title: str, out_name: str) -> None:
    text = text_path.read_text().rstrip("\n")
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
    except Exception:
        font = ImageFont.load_default()

    lines = text.split("\n")
    # measure
    tmp_img = Image.new("RGB", (10, 10))
    d = ImageDraw.Draw(tmp_img)
    line_h = 20
    max_w = 0
    for ln in lines:
        bbox = d.textbbox((0, 0), ln, font=font)
        max_w = max(max_w, bbox[2] - bbox[0])

    pad = 20
    w = max_w + pad * 2
    h = line_h * len(lines) + pad * 2
    inner = Image.new("RGB", (w, h), (18, 18, 20))
    di = ImageDraw.Draw(inner)
    green = (120, 220, 130)
    white = (225, 225, 225)
    for i, ln in enumerate(lines):
        color = green if ln.strip().startswith("wrote") or "speedup" in ln else white
        di.text((pad, pad + i * line_h), ln, font=font, fill=color)

    window = _wrap_as_window(inner, title)
    out_path = RESULTS / out_name
    window.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    make_code_screenshot(
        HERE / "data_structures.py", "data_structures.py — LinkedList vs. ContiguousArray",
        "screenshot_code_data_structures.png", start_line=44, end_line=95,
    )
    make_code_screenshot(
        HERE / "particle_layout.py", "particle_layout.py — AoS vs. SoA kinetic-energy kernel",
        "screenshot_code_particle_layout.png", start_line=68, end_line=91,
    )
    make_terminal_screenshot(
        RESULTS / "console_output.txt", "python3 benchmark.py",
        "screenshot_terminal_output.png",
    )
