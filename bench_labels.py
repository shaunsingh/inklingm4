"""Score small text on every sidebar and toolbar control without model fallback."""
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from labels import center, png_bytes, scans

ROOT = Path(__file__).parent


def controls():
    for i, name in enumerate('Mailbox Inbox Starred Scheduled Sent Drafts Archive Trash'.split()):
        yield name, 65, 36 + 44*i
    for i, name in enumerate('Compose Reply Forward Move Print Delete Search Settings'.split()):
        yield name, 282 + 130*i, 32


def measure(im, targets):
    start = time.perf_counter()
    native, alternate = scans(png_bytes(im))
    print('scan seconds', round(time.perf_counter()-start, 3))
    for mode, extra in [('native', ()), ('adaptive', alternate)]:
        hits, misses, wrong = [], [], []
        for name, x, y in targets:
            p = center(native, name, extra)
            if not p:
                misses.append(name)
            elif abs(p['x']*im.width/1000-x) < 50 and abs(p['y']*im.height/1000-y) < 16:
                hits.append(name)
            else:
                wrong.append(name)
        print(mode, len(hits), '/', len(targets), 'wrong', wrong, 'miss', misses, flush=True)
        if wrong:
            raise SystemExit(1)


def panel(dark):
    # Different labels, font and contrast than the development inbox.
    image = Image.new('RGB', (960, 540), '#151821' if dark else '#f4f7fa')
    draw = ImageDraw.Draw(image)
    targets = []
    labels = 'Rename Undo Connect Publish Download Update Duplicate Sort Import Open Share Browse'.split()
    for i, label in enumerate(labels):
        x, y = 120 + 240*(i%4), 90 + 180*(i//4)
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Verdana.ttf', 13 + 2*(i//4))
        draw.text((x, y), label, font=font, fill='#f4f7fa' if dark else '#151821', anchor='mm')
        targets.append((label, x, y))
    return image, targets


if __name__ == '__main__':
    if not (ROOT / 'inbox.png').exists():
        from bench_inkling import inbox
        inbox()
    with Image.open(ROOT / 'inbox.png') as im:
        measure(im, list(controls()))
    for dark in (False, True):
        measure(*panel(dark))
