"""Put two screenshots side by side at the same height, with a label above each (old dashboard vs new GUI).

    pixi run --as-is -e station python tools/compare_shots.py OLD.png NEW.png OUT.png [--labels old new]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAGE = (249, 249, 247)
INK = (11, 11, 11)
GAP, LABEL_H = 24, 44


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def compose(old, new, out, labels=("old", "new")):
    """Scale both images to the taller one's height, place them left/right with labels; returns the out path."""
    imgs = [Image.open(p).convert("RGB") for p in (old, new)]
    h = max(im.height for im in imgs)
    imgs = [im if im.height == h else im.resize((round(im.width * h / im.height), h), Image.LANCZOS) for im in imgs]
    w = sum(im.width for im in imgs) + GAP * (len(imgs) + 1)
    canvas = Image.new("RGB", (w, h + LABEL_H + GAP), PAGE)
    draw, font = ImageDraw.Draw(canvas), _font(26)
    x = GAP
    for im, label in zip(imgs, labels):
        draw.text((x, 8), f"{label}  ({im.width}x{im.height})", fill=INK, font=font)
        canvas.paste(im, (x, LABEL_H))
        draw.rectangle([x - 1, LABEL_H - 1, x + im.width, LABEL_H + h], outline=(200, 200, 200))
        x += im.width + GAP
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("out")
    ap.add_argument("--labels", nargs=2, default=("old", "new"))
    a = ap.parse_args()
    print(compose(a.old, a.new, a.out, tuple(a.labels)))


if __name__ == "__main__":
    main()
