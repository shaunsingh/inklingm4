"""Compare greedy DSpark verification widths with one model load, offline."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from runtime_mlx import inkling, server
from labels import CLICK
from inkling_server import Inkling, MODELS, OutputParser, decode, normalize_messages

PROMPTS = {
    'planets': 'List the planets of the solar system in order starting with Mercury. Answer in one sentence.',
    'code': 'Write a Python function binary_search(xs, target) returning the index or -1. Code only.',
    'prose': 'In one paragraph explain why an image cache needs to check pixels as well as dimensions.',
}


def load():
    parser = argparse.ArgumentParser()
    server.add_serve_args(parser)
    parser.set_defaults(device='mlx')
    args = parser.parse_args([
        str(MODELS / 'inkling'), '--model-id', 'inkling-2-mini', '--drafter',
        str(MODELS / 'drafter/mtp_4bit_5p4gb_v2.safetensors'), '--max-batch', '1',
        '--context', '32768', '--global-kv', 'fp16', '--codec', 'latin', '--prefill-chunk', '1024',
        '--reasoning-effort', 'low', '--temp', '0',
    ])
    return Inkling(args)


def dialog(side):
    path = Path(__file__).with_name(f'target-{side}.png')
    data = base64.b64encode(path.read_bytes()).decode()
    content = [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + data}},
        {'type': 'text', 'text': 'Click the center of the Save button. Call click once, using normalized 0-1000 coordinates.'},
    ]
    return {'messages': [{'role': 'user', 'content': content}], 'tools': [CLICK]}


def measure(engine, prompt, width, limit):
    if isinstance(prompt, str):
        prompt = {'messages': [{'role': 'user', 'content': prompt}]}
    start = perf_counter()
    job = engine.prepare(dict(prompt, cache_prompt=False, max_tokens=limit))
    tools = []
    stats = {}
    tokens = []

    def collect(kind, value):
        if kind == 'tool':
            tools.append(value['function'])

    def observed(*args, **kwargs):
        gen = decode(*args, width=width, **kwargs)
        try:
            for chunk in gen:
                tokens.extend(map(int, chunk))
                yield chunk
        finally:
            gen.close()
            stats.update(kwargs['stats_out'])

    with patch.object(inkling, 'stream_dspark', observed):
        usage, finish = engine.run(job, collect, lambda: False)
    count = usage['completion_tokens']
    if not count or not stats.get('decode_tok_s'):
        raise RuntimeError(f'No decode measurement: {stats}')
    digest = hashlib.sha256(str(tokens[:count]).encode()).hexdigest()[:12]
    detail = (f"{count} tokens, {finish}, {digest}, {perf_counter() - start:.2f}s wall, "
              f"{stats['tokens_per_check']} tokens/check, {stats['median_round_ms']} ms/check (median)")
    return stats['decode_tok_s'], detail, tools


def hit(side, tools):
    if len(tools) != 1 or tools[0]['name'] != 'click':
        return False
    try:
        point = json.loads(tools[0]['arguments'])
        x, y = point['x'], point['y']
    except (ValueError, KeyError, TypeError):
        return False
    start = 125 if side == 'left' else 575
    return type(x) is int and type(y) is int and start <= x < start + 300 and 525 <= y < 750


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--widths', type=int, choices=(0, 3, 4, 5, 6), nargs='+', default=[0, 3, 4],
                        help='0 for EAGLE-2 (INKLING_M4_ACCEL=0 for stock), otherwise linear DSpark block width')
    parser.add_argument('--limit', type=int, default=128, help='Token cap per prompt including reasoning')
    parser.add_argument('--dialogs', action='store_true', help='Also score two model-only Save proposals')
    parser.add_argument('--repeats', type=int, default=1, help='Number of text sweeps, rotating the first width')
    parser.add_argument('--cache-mib', type=int, choices=(256, 1024), default=Inkling.cache_mib,
                        help='MLX allocation cache in MiB, independent of prompt reuse')
    args = parser.parse_args()
    if not 8 <= args.limit <= 4096:
        parser.error('--limit must be between 8 and 4096')
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    server.OutputParser = OutputParser
    server.normalize_messages = normalize_messages
    Inkling.cache_mib = args.cache_mib
    engine = load()
    try:
        rates = {width: [] for width in args.widths}
        for width in rates:
            measure(engine, 'Count from 1 to 20.', width, 12)
        order = list(rates)
        for run in range(args.repeats):
            for i, (case, text) in enumerate(PROMPTS.items()):
                offset = (i + run) % len(order)
                for width in order[offset:] + order[:offset]:
                    speed, detail, _ = measure(engine, text, width, args.limit)
                    rates[width].append(speed)
                    print(case, width, speed, detail, flush=True)
        for width, samples in rates.items():
            print('width', width, 'median decode tok/s', median(samples))
        if args.dialogs:
            for side in ('left', 'right'):
                for width in (order if side == 'left' else reversed(order)):
                    speed, detail, tools = measure(engine, dialog(side), width, 384)
                    result = 'hit' if hit(side, tools) else 'miss'
                    print(side, width, speed, detail, result, tools, flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
