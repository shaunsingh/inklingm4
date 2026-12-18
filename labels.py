"""Opt-in literal label grounding via local Apple Vision. No desktop access."""
import io
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps

HELPER = Path(__file__).with_name('locate-fast')
CLICK = {'type': 'function', 'function': {
    'name': 'click', 'description': 'Click a position, normalized from 0 to 1000 on each axis, origin top left.',
    'parameters': {'type': 'object', 'properties': {k: {'type': 'integer'} for k in 'xy'}, 'required': ['x', 'y']}}}
COMMAND = re.compile(
    r'Click (?:"([^"\r\n]{1,80})"|(?:the (?:center of the )?)?([\w&+-][\w &+-]{0,79}?) button)'
    r'\.?(?: Call click once, using normalized 0-1000 coordinates\.)?', re.I)


def requested_label(req):
    # Match the full click contract. A custom description can change units or add conditions.
    if (req.get('grounding') != 'labels' or req.get('tools') != [CLICK]
            or req.get('tool_choice', 'auto') != 'auto' or len(req['messages']) != 1):
        return None
    msg = req['messages'][0]
    parts = msg.get('content')
    if msg.get('role') != 'user' or not isinstance(parts, list) or len(parts) != 2:
        return None
    texts = [p.get('text') for p in parts if isinstance(p, dict) and p.get('type') == 'text']
    if len(texts) != 1 or not isinstance(texts[0], str):
        return None
    match = COMMAND.fullmatch(texts[0].strip())
    return (match[1] or match[2]).strip() if match else None


def center(labels, target, alternate=()):
    def key(text):
        return ' '.join(text.casefold().split())

    boxes = []
    for observations in (labels, alternate):
        matches = [item for item in observations if key(item['text']) == key(target)]
        if not matches:
            continue
        if len(matches) != 1 or not matches[0]['confidence'] >= 0.5:
            return None
        left, top, right, bottom = matches[0]['box']
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            return None
        boxes.append((left, top, right, bottom))
    if not boxes:
        return None
    # Require agreement when both scales see the label.
    left, top, right, bottom = boxes[0]
    x, y = (left + right)/2, (top + bottom)/2
    if all(l <= x <= r and t <= y <= b for l, t, r, b in boxes):
        return {'x': round(1000*x), 'y': round(1000*y)}
    return None


def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG', compress_level=1)
    return buf.getvalue()


def recognize(png):
    result = subprocess.run([HELPER], input=png, capture_output=True, check=True, timeout=2)
    return json.loads(result.stdout)


@lru_cache(maxsize=1)
def scans(png):
    native = recognize(png)
    with Image.open(io.BytesIO(png)) as im:
        # Vision's fast recognizer often confuses thin strokes at desktop font sizes.
        if native and all((o['box'][3] - o['box'][1])*im.height >= 16 for o in native):
            return native, ()
        enlarged = im.resize((2*im.width, 2*im.height), Image.Resampling.LANCZOS)
        contrast = ImageOps.grayscale(enlarged).point(lambda v: max(0, min(255, (v-105)*3)))
        return native, recognize(png_bytes(contrast))


def locate(image, target):
    try:
        native, alternate = scans(png_bytes(image))
        return center(native, target, alternate)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, AttributeError):
        return None
