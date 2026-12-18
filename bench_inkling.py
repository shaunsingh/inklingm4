"""Measure proposed clicks against synthetic fixtures without executing them."""
import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from labels import CLICK

ROOT = Path(__file__).resolve().parent


def propose(file, instruction, mode, limit, effort=None, *, max_side=None, cache=True):
    path = ROOT / file
    if max_side:
        from PIL import Image
        with Image.open(path) as im:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, 'PNG')
            raw = buf.getvalue()
    else:
        raw = path.read_bytes()
    png = base64.b64encode(raw).decode()
    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + png}}
    req = {'messages': [{'role': 'user', 'content': [image, {'type': 'text', 'text': instruction}]}],
           'model': 'inkling-2-mini', 'tools': [CLICK], 'max_tokens': limit, 'cache_prompt': cache}
    if effort is not None:
        req['reasoning_effort'] = effort
    if mode == 'named':
        req['tool_choice'] = {'type': 'function', 'function': {'name': 'click'}}
    elif mode != 'auto':
        req['grounding'] = mode
    request = urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions', json.dumps(req).encode(),
                                     {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=240) as response:
        data = json.load(response)
    elapsed = time.perf_counter() - start
    choice = data['choices'][0]
    calls = choice['message'].get('tool_calls', [])
    point = {}
    if len(calls) == 1 and calls[0]['function']['name'] == 'click':
        point = json.loads(calls[0]['function']['arguments'])
    return elapsed, choice['finish_reason'], point, data['usage']


def inbox():
    """Render a small-font desktop layout to expose over-aggressive downsampling."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new('RGB', (1280, 800), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 15)
    draw.rectangle((0, 0, 207, 799), fill='#eaf0f9')
    draw.rectangle((208, 0, 1279, 64), fill='#f7f8fa')
    for i, name in enumerate(['Mailbox', 'Inbox', 'Starred', 'Scheduled', 'Sent', 'Drafts', 'Archive', 'Trash']):
        draw.text((36, 36 + 44*i), name, font=font, fill='#142e62', anchor='lm')
    for i, name in enumerate(['Compose', 'Reply', 'Forward', 'Move', 'Print', 'Delete', 'Search', 'Settings']):
        x = 282 + 130*i
        draw.rounded_rectangle((x-50, 16, x+50, 48), radius=7, outline='#b0b6c2', fill='white')
        draw.text((x, 32), name, font=font, fill='#172432', anchor='mm')
    for i, subject in enumerate(['Re: design review', 'All hands', 'Photos', 'Friday schedule', 'Quarterly numbers',
                                 'Project updates', 'Welcome', 'Monthly report', 'New location', 'Conference notes',
                                 'Upcoming events', 'Booking confirmation', 'Team lunch', 'Minutes', 'Summary']):
        y = 90 + 48*i
        draw.line((210, y+22, 1279, y+22), fill='#e0e5ed')
        for x, label in [(240, ['Studio', 'Operations', 'Office'][i%3]), (440, subject), (1190, f'{17-i}:30')]:
            draw.text((x, y), label, font=font, fill='#172432', anchor='lm')
    image.save(ROOT / 'inbox.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['auto', 'named', 'labels'])
    parser.add_argument('--limit', type=int, default=768)
    parser.add_argument('--both', action='store_true')
    parser.add_argument('--brief', action='store_true', help='Use short quoted labels on the dialogs')
    parser.add_argument('--effort', choices=['none', 'minimal', 'low'])
    parser.add_argument('--toolbar', action='store_true', help='Include smaller labels and an icon')
    parser.add_argument('--max-side', type=int, help='Downsample fixtures before upload, keeping aspect ratio')
    parser.add_argument('--inbox', action='store_true', help='Test only the 1280x800 small-font inbox')
    args = parser.parse_args()
    if args.inbox:
        if not (ROOT / 'inbox.png').exists():
            inbox()
        for target, x, y in [('Forward', 542, 32), ('Drafts', 60, 256), ('Print', 802, 32), ('Scheduled', 70, 168)]:
            elapsed, finish, p, usage = propose('inbox.png', f'Click "{target}"', args.mode, args.limit, args.effort,
                                                max_side=args.max_side)
            hit = abs(p.get('x', -100) * 1.28 - x) < 50 and abs(p.get('y', -100) * .8 - y) < 16
            print(target, round(elapsed, 3), finish, p, 'hit' if hit else 'miss', usage, flush=True)
        raise SystemExit
    for side in ('left', 'right'):
        for target in (['Save', 'Discard'] if args.both else ['Save']):
            text = (f'Click "{target}"' if args.brief else
                    f'Click the center of the {target} button. Call click once, using normalized 0-1000 coordinates.')
            elapsed, finish, p, usage = propose(f'target-{side}.png', text, args.mode, args.limit, args.effort,
                                                max_side=args.max_side)
            x0 = 125 if (side == 'left') == (target == 'Save') else 575
            hit = x0 <= p.get('x', -1) < x0 + 300 and 525 <= p.get('y', -1) < 750
            print(side, target, round(elapsed, 3), finish, p, 'hit' if hit else 'miss', usage, flush=True)
    if args.toolbar:
        for target, x, y in [('Export PDF', 992, 45), ('New Tab', 110, 45), ('Preview', 490, 45), ('+', 1030, 560)]:
            text = f'Click "{target}"'
            elapsed, finish, p, usage = propose('toolbar.png', text, args.mode, args.limit, args.effort,
                                                max_side=args.max_side)
            dx, dy = p.get('x', -100) * 1.12 - x, p.get('y', -100) * .64 - y
            hit = dx*dx + dy*dy < 46**2 if target == '+' else abs(dx) < 46 and abs(dy) < 18
            print(target, round(elapsed, 3), finish, p, 'hit' if hit else 'miss', usage, flush=True)
