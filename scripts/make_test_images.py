"""Generate the Phase 3 test images with Pillow (deterministic).

benchmark/images/receipt.jpg   shop receipt with item prices, tax and total
benchmark/images/bar_chart.png bar chart with labelled values
benchmark/images/expected.json ground truth for later benchmark rows
Run: python scripts/make_test_images.py
"""
from __future__ import annotations

import json
import random
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmark" / "images"

MONO = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Courier.ttc",
        "/System/Library/Fonts/Monaco.ttf", "DejaVuSansMono.ttf"]
SANS = ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans.ttf"]


def font(candidates: list[str], size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    for path in candidates:
        try:
            return ImageFont.truetype(path, size, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


# --- Receipt ------------------------------------------------------------------

ITEMS = [
    ("ORGANIC BANANAS", "2.49"),
    ("WHOLE MILK 1 GAL", "4.29"),
    ("SOURDOUGH LOAF", "5.99"),
    ("FREE-RANGE EGGS 12CT", "6.49"),
    ("AGED CHEDDAR 8OZ", "7.25"),
    ("COFFEE BEANS 1LB", "13.99"),
]
TAX_RATE = Decimal("0.0825")


def receipt_totals() -> dict[str, str]:
    subtotal = sum(Decimal(p) for _, p in ITEMS)
    tax = (subtotal * TAX_RATE).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {"subtotal": f"{subtotal:.2f}", "tax": f"{tax:.2f}", "total": f"{subtotal + tax:.2f}"}


def make_receipt(path: Path) -> dict:
    rng = random.Random(7)
    w, h = 560, 980
    paper = Image.new("RGB", (w, h), (250, 248, 240))
    d = ImageDraw.Draw(paper)
    f_big, f, f_small = font(MONO, 34, 1), font(MONO, 22), font(MONO, 17)
    totals = receipt_totals()

    def center(y: int, text: str, fnt) -> None:
        tw = d.textlength(text, font=fnt)
        d.text(((w - tw) / 2, y), text, fill=(35, 35, 35), font=fnt)

    def row(y: int, left: str, right: str, fnt=f) -> None:
        d.text((40, y), left, fill=(35, 35, 35), font=fnt)
        d.text((w - 40 - d.textlength(right, font=fnt), y), right, fill=(35, 35, 35), font=fnt)

    def dashes(y: int) -> None:
        d.text((40, y), "-" * 38, fill=(90, 90, 90), font=f_small)

    y = 40
    center(y, "GREEN LEAF MARKET", f_big); y += 52
    center(y, "418 Alder Street, Portland OR", f_small); y += 26
    center(y, "Tel (503) 555-0148", f_small); y += 40
    row(y, "12/04/2026  17:42", "STORE 027", f_small); y += 26
    row(y, "CASHIER: MAYA", "LANE 3", f_small); y += 34
    dashes(y); y += 32
    for name, price in ITEMS:
        row(y, name, f"${price}"); y += 36
    dashes(y); y += 32
    row(y, "SUBTOTAL", f"${totals['subtotal']}"); y += 36
    row(y, "TAX 8.25%", f"${totals['tax']}"); y += 44
    row(y, "TOTAL", f"${totals['total']}", font(MONO, 30, 1)); y += 54
    row(y, "CARD PAYMENT", f"${totals['total']}", f_small); y += 26
    row(y, "ITEMS SOLD", str(len(ITEMS)), f_small); y += 40
    dashes(y); y += 34
    center(y, "THANK YOU FOR SHOPPING LOCAL!", f_small); y += 40

    # Barcode.
    x = 110
    while x < w - 110:
        bar = rng.choice([2, 2, 3, 4])
        d.rectangle([x, y, x + bar, y + 70], fill=(30, 30, 30))
        x += bar + rng.choice([2, 3, 4])
    y += 80
    center(y, "0 27031 20461 8", f_small)

    # Paper texture, then a slightly rotated "photo" on a table.
    noise = Image.effect_noise((w, h), 9).convert("RGB")
    paper = Image.blend(paper, noise, 0.04).filter(ImageFilter.GaussianBlur(0.4))
    canvas = Image.new("RGB", (w + 160, h + 120), (118, 96, 74))
    paper = paper.rotate(-2.2, expand=True, fillcolor=(118, 96, 74), resample=Image.BICUBIC)
    canvas.paste(paper, (60, 45))
    canvas.save(path, quality=90)
    return {"file": path.name, "kind": "receipt", "store": "Green Leaf Market",
            "items": dict(ITEMS), "tax_rate": "8.25%", **totals}


# --- Bar chart ----------------------------------------------------------------

BARS = [("Q1", 12.4), ("Q2", 18.9), ("Q3", 15.2), ("Q4", 23.7)]


def make_bar_chart(path: Path) -> dict:
    w, h = 900, 600
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    f_title, f, f_val = font(SANS, 28, 1), font(SANS, 20), font(SANS, 22, 1)
    left, right, top, bottom = 110, 860, 110, 510
    ymax = 25

    title = "NovaPay new sign-ups by quarter, 2026 (thousands)"
    d.text(((w - d.textlength(title, font=f_title)) / 2, 30), title, fill=(25, 25, 25), font=f_title)

    for tick in range(0, ymax + 1, 5):
        y = bottom - (bottom - top) * tick / ymax
        d.line([left, y, right, y], fill=(225, 225, 225), width=1)
        label = str(tick)
        d.text((left - 14 - d.textlength(label, font=f), y - 12), label, fill=(80, 80, 80), font=f)
    d.line([left, top, left, bottom], fill=(60, 60, 60), width=2)
    d.line([left, bottom, right, bottom], fill=(60, 60, 60), width=2)

    slot = (right - left) / len(BARS)
    for i, (label, value) in enumerate(BARS):
        x0 = left + slot * i + slot * 0.2
        x1 = left + slot * (i + 1) - slot * 0.2
        y = bottom - (bottom - top) * value / ymax
        d.rectangle([x0, y, x1, bottom], fill=(42, 110, 187))
        val = f"{value:.1f}"
        d.text(((x0 + x1) / 2 - d.textlength(val, font=f_val) / 2, y - 32), val, fill=(25, 25, 25), font=f_val)
        d.text(((x0 + x1) / 2 - d.textlength(label, font=f) / 2, bottom + 12), label, fill=(60, 60, 60), font=f)

    ylab = Image.new("RGBA", (300, 30), (255, 255, 255, 0))
    ImageDraw.Draw(ylab).text((0, 0), "Sign-ups (thousands)", fill=(80, 80, 80), font=f)
    ylab = ylab.rotate(90, expand=True)
    img.paste(ylab, (18, top + 40), ylab)
    img.save(path)
    values = dict(BARS)
    return {"file": path.name, "kind": "bar_chart", "values": values,
            "highest": max(values, key=values.get), "total": round(sum(values.values()), 1)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    expected = [make_receipt(OUT / "receipt.jpg"), make_bar_chart(OUT / "bar_chart.png")]
    (OUT / "expected.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    for e in expected:
        print(f"wrote {OUT / e['file']}")
    print(f"wrote {OUT / 'expected.json'}")


if __name__ == "__main__":
    main()
