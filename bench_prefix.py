"""Compare changed pixels or changed questions with and without prompt reuse."""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path
from statistics import median

from bench_inkling import propose

ROOT = Path(__file__).parent
URL = 'http://127.0.0.1:8080/v1/chat/completions'


def probe(side, cache):
    image = base64.b64encode((ROOT / f'target-{side}.png').read_bytes()).decode()
    catalog = '\n'.join(f'File {i}: record {i*13}.' for i in range(540))
    parts = [{'type': 'text', 'text': 'Archived records:\n' + catalog},
             {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + image}},
             {'type': 'text', 'text': 'Which button is on the right in this screenshot? Reply only with its label.'}]
    req = {'model': 'inkling-2-mini', 'cache_prompt': cache, 'reasoning_effort': 'none',
           'messages': [{'role': 'user', 'content': parts}], 'temperature': 0, 'max_tokens': 96}
    start = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(req).encode(),
                                {'Content-Type': 'application/json'}), timeout=240) as response:
        data = json.load(response)
    usage = data['usage']
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    choice = data['choices'][0]
    text = (choice['message'].get('content') or '').strip()
    print(side, cache, usage['prompt_tokens'], cached, round(time.perf_counter()-start, 2),
          choice['finish_reason'], text, flush=True)
    return text, cached, usage['prompt_tokens']


def changed_questions():
    """Time one-token HTTP responses, independent of how much reasoning follows."""
    for image, labels, patches in [
        ('toolbar.png', ['New Tab', 'Preview', 'Export PDF', '+'], 448),
        ('inbox.png', ['Forward', 'Drafts', 'Print', 'Scheduled'], 640),
    ]:
        # Warm up the frame without using any of the timed questions.
        propose(image, 'Describe this screen.', 'auto', 1, 'none')
        samples = {True: [], False: []}
        for i, label in enumerate(labels):
            for reuse in ((True, False) if i % 2 == 0 else (False, True)):
                elapsed, _, _, usage = propose(image, f'Click "{label}"', 'auto', 1, 'none', cache=reuse)
                cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
                print(image, label, 'reuse' if reuse else 'bypass', round(elapsed, 3), cached, flush=True)
                if usage['completion_tokens'] != 1:
                    raise SystemExit('Expected one completion token')
                if reuse and not patches <= cached < usage['prompt_tokens'] - 1:
                    raise SystemExit('Expected the shared screenshot, not an identical retry')
                if not reuse and cached:
                    raise SystemExit('Unexpected reuse on bypass')
                samples[reuse].append(elapsed)
        print(image, 'median one-token HTTP seconds:',
              'reuse', round(median(samples[True]), 3), 'bypass', round(median(samples[False]), 3))


def changed_pixels():
    left, _, n = probe('left', True)
    right, shared, m = probe('right', True)
    retry, repeated, _ = probe('right', True)
    reference, bypass, _ = probe('right', False)
    if not (left == 'Discard' and right == retry == reference == 'Save'):
        raise SystemExit('Wrong label or cache-dependent answer')
    # The 800 x 400 fixture adds 200 patches, then the question and chat suffix.
    if not (n == m and 3840 < shared <= m - 200 and repeated == m-1 and bypass == 0):
        raise SystemExit('Unexpected prefix reuse')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', action='store_true', help='Vary the question after a fixed image')
    if parser.parse_args().frame:
        changed_questions()
    else:
        changed_pixels()
