"""Compare independent image prompts with identical token IDs, with and without reuse."""
import base64
import json
import time
import urllib.request
from pathlib import Path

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


if __name__ == '__main__':
    left, _, n = probe('left', True)
    right, shared, m = probe('right', True)
    retry, repeated, _ = probe('right', True)
    reference, bypass, _ = probe('right', False)
    if not (left == 'Discard' and right == retry == reference == 'Save'):
        raise SystemExit('Wrong label or cache-dependent answer')
    # The 800 x 400 fixture adds 200 patches, then the question and chat suffix.
    if not (n == m and 3840 < shared <= m - 200 and repeated == m-1 and bypass == 0):
        raise SystemExit('Unexpected prefix reuse')
