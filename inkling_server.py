"""Single-stream Inkling 2 on MLX. LookAtMyQuant 0.8.7 + MLX-VLM 0.8.5 vision."""
import base64
import hashlib
import io
import json
import os
import re
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from runtime_mlx import inkling, lora_io, server
from runtime_mlx.inkling import PromptCache
from runtime_mlx.inkling.generate import _prefill, stream_dspark
import labels
from vendor.mlx_vlm.models.inkling2.vision import VisionModel

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.environ.get('INKLING_MODELS') or ROOT / 'models').expanduser()
IMAGE = 200054
KINDS = ('image', 'image_url', 'input_image')
normalize_text = server.normalize_messages


def normalize_messages(messages, **kwargs):
    # Let Inkling's own Jinja template delimit image parts in user and tool turns.
    normalized = normalize_text(messages, **kwargs)
    for raw, msg in zip(messages, normalized, strict=True):
        parts = raw.get('content')
        if isinstance(parts, list) and any(isinstance(p, dict) and p.get('type') in KINDS for p in parts):
            msg['content'] = parts
    return normalized


def screenshot(part):
    url = server._image_source(part)
    if not url.startswith('data:image/') or ';base64,' not in url:
        raise server.RequestError(400, 'Send screenshots as base64 image data URLs')
    try:
        data = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(data), formats=['PNG', 'JPEG', 'WEBP']) as im:
            if im.width * im.height > 20_000_000:
                raise server.RequestError(413, 'Image exceeds 20 megapixels')
            im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            return ImageOps.exif_transpose(im).convert('RGB')
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise server.RequestError(400, 'Invalid PNG, JPEG or WebP image') from exc


def grid(im):
    return (im.height + 39) // 40, (im.width + 39) // 40


def encode(tower, im):
    rows, cols = grid(im)
    pixels = np.full((rows * 40, cols * 40, 3), -1, np.float32)
    pixels[:im.height, :im.width] = np.asarray(im)
    pixels = pixels / 127.5 - 1
    patches = pixels.reshape(rows, 40, cols, 40, 3).transpose(0, 2, 1, 3, 4)
    result = tower(mx.array(patches.reshape(-1, 40, 40, 3)), image_grid_thw=[[1, rows, cols]])
    mx.eval(result)
    return result


def vision_tower(model):
    config = json.loads((model / 'config.json').read_text())['vision_config']
    tower = VisionModel(SimpleNamespace(num_channels=3, rope_theta=10000., **config))
    weights = mx.load(str(model / 'vision_bf16.safetensors'))
    def key(name):
        name = name.removeprefix('model.visual.').removeprefix('backbone.')
        return (name.replace('ln_pre.', 'pre_layernorm.')
                .replace('.ln_1.', '.layernorm_before.').replace('.ln_2.', '.layernorm_after.')
                .replace('.ls_1.gamma', '.lambda_1').replace('.ls_2.gamma', '.lambda_2')
                .replace('.mlp.c_fc.', '.mlp.fc1.').replace('.mlp.c_proj.', '.mlp.fc2.'))
    tower.load_weights([(key(k), v) for k, v in weights.items()], strict=True)
    tower.eval()
    mx.eval(tower.parameters())
    return tower


def attach(model):
    # Original Inkling wo_ud corresponds to the output linear, not the gate.
    adapter = lora_io.load_adapter(MODELS / 'adapter')
    mapped = {}
    for name, value in adapter.weights.items():
        match = re.search(r'layers\.(\d+)\.attn\.wo_ud$', name)
        if not match:
            raise ValueError(f'Unexpected adapter key: {name}')
        mapped[f'layers.{match[1]}.self_attn.o_proj.linear'] = value
    adapter.weights = mapped
    stats = model.attach_adapter([adapter])
    if stats['matched_matrices'] != 20 or stats['unmatched_matrices']:
        raise ValueError(f'Incomplete adapter: {stats}')
    server.log('OpenUncensored: 20/20 attention projections attached')


class ImageCache(PromptCache):
    """Require both token and image identity for each cached prefix."""
    fingerprints = ()
    # Droid shared 3,892 to 4,220 tokens across fresh launches. Round down to 256.
    prefix_size = 3840
    # Bound the extra KV state to six prefill chunks, even on long transcripts.
    image_prefix_limit = 6144
    prefix = None
    frame = None

    def clear(self):
        self.prefix = None
        self.frame = None
        super().clear()

    def _checkpoint(self, ids):
        """Return the prefix length and any images it covers, or zero to skip."""
        if IMAGE not in ids:
            return self.prefix_size, ()
        boundary = ids.index(IMAGE)
        if boundary < 256:
            # A short header followed by one screenshot: reuse all its patches
            # across different questions. Never split an image or cache history.
            if len(self.fingerprints) == 1:
                end = len(ids) - ids[::-1].index(IMAGE)
                if 256 <= end <= 1855:  # 255 header tokens + 40 x 40 patches
                    return end, self.fingerprints
            return 0, ()
        # Long instructions: reuse text even when pixels change. Prefer the
        # shorter Droid checkpoint when only the leading instructions match.
        n = self.prefix_size
        previous = self.prefix['tokens'] if self.prefix is not None else []
        if len(previous) >= n and previous[:n] == ids[:n]:
            return n, ()
        return min(boundary, self.image_prefix_limit), ()

    def prefill(self, m, prompt_ids, **kwargs):
        draft = kwargs.get('drafter')
        if self._owner is None or self._owner[0] is not m or self._owner[1] is not draft:
            self.clear()
            self._owner = (m, draft)
        if self.max_entries < 1 or self._match(prompt_ids, draft is not None) is not None:
            return super().prefill(m, prompt_ids, **kwargs)

        self.frame = None
        n, images = self._checkpoint(prompt_ids)
        if not n or len(prompt_ids) <= n + 1:
            return super().prefill(m, prompt_ids, **kwargs)

        if not images:
            self.prefix = None
        if draft is not None:
            draft.reset()
        _, state, taps, start = _prefill(
            m, prompt_ids[:n], m.make_cache(), ordered=False, output_head=False,
            prefill_chunk=kwargs['prefill_chunk'], tap_visits=kwargs.get('tap_visits', ()), drafter=draft)
        if draft is not None:
            draft.push_context(taps, start_pos=start)
        snapshot = dict(tokens=list(prompt_ids[:n]), cache=state, images=images,
                        drafter=draft.context_state() if draft is not None else None)
        if images:
            self.frame = snapshot
        else:
            self.prefix = snapshot
        # Same-request prefill does not count as a hit in API usage.
        result = super().prefill(m, prompt_ids, **kwargs)
        return (*result[:-1], 0)

    def _match(self, ids, drafting):
        hit = super()._match(ids, drafting)
        for entry in (hit, self.frame, self.prefix):
            if entry is None or (entry['drafter'] is not None) != drafting:
                continue
            n = len(entry['tokens'])
            saved = entry['images']
            if n < len(ids) and ids[:n] == entry['tokens'] and saved == self.fingerprints[:len(saved)]:
                return entry
        return None

    def _store(self, tokens, cache, drafter):
        super()._store(tokens, cache, drafter)
        if self._entries and self._entries[0]['tokens'] == tokens:
            self._entries[0]['images'] = self.fingerprints


class SelectedTool(frozenset):
    """A named OpenAI tool choice whose call header was already prefilled."""


class OutputParser(server.OutputParser):
    def __init__(self, tokenizer, ids, tool_names=()):
        super().__init__(tokenizer, ids, tool_names)
        if isinstance(tool_names, SelectedTool):
            self.state = 'tool'
            self.tool_name = next(iter(tool_names))
        self.candidate = []

    def feed(self, token):
        # Some quantized turns start a tool header as text. Buffer only a
        # possible declared name, and require the real tool delimiter token.
        if self.tool_names and self.state in ('between', 'text') and not self.seen['content']:
            if token == self.I['tool_json'] and self.candidate and self._dec(self.candidate) in self.tool_names:
                self.state, self.header = 'header', self.candidate
                self.candidate = []
            elif token not in self.I.values() and len(self.candidate) < 64:
                prefix = self._dec([*self.candidate, token])
                if any(name.startswith(prefix) for name in self.tool_names):
                    self.candidate.append(token)
                    return []
        events = self._release()
        events.extend(super().feed(token))
        return events

    def _release(self):
        out = []
        for token in self.candidate:
            out.extend(super().feed(token))
        self.candidate = []
        return out

    def close(self):
        return self._release() + super().close()


def decode(model, drafter, ids, *, width, **options):
    """Use narrow linear verification only for greedy single-stream requests."""
    if width and options['temp'] == 0:
        options.update(draft_len=width, ngram=True, ngram_max_draft=8)
    return stream_dspark(model, drafter, ids, **options)


class Inkling(server.Engine):
    cache_mib = 256

    def _load(self, args):
        if args.max_batch != 1:
            raise ValueError('Image embedding requires single-stream inference')
        # Avoid paging resident weights during generation. Respect the system's Metal limit.
        limit = mx.device_info()['max_recommended_working_set_size']
        resident = min(limit, 6_400_000_000)
        mx.set_wired_limit(resident)
        mx.set_cache_limit(self.cache_mib * 1024**2)
        server.log(f'Metal resident limit {resident/1e9:.2f} GB of {limit/1e9:.2f} GB, '
                   f'MLX allocation cache {self.cache_mib} MiB')
        super()._load(args)
        self.max_concurrent = 1
        if args.prompt_cache:
            self.prompt_cache = ImageCache(max_entries=1)
        attach(self.m)
        self.tower = vision_tower(Path(args.model))
        server.log(f'BF16 vision loaded. MLX active {mx.get_active_memory()/1e9:.2f} GB')

    def prepare(self, req):
        model_id = self.args.model_id or Path(self.args.model).name
        if req.get('model', model_id) != model_id:
            raise server.RequestError(409, f'Active model is {model_id}', 'model_changed')
        original = req
        choice = req.get('tool_choice')
        selected = isinstance(choice, dict) or choice == 'required'
        if selected:
            req = dict(req, tool_choice='auto')
            tools, names = server.request_tools(req)
            if choice == 'required' and len(names) == 1:
                name = next(iter(names))
            elif isinstance(choice, dict) and choice.get('type') == 'function' and isinstance(choice.get('function'), dict):
                name = choice['function'].get('name')
            else:
                name = None
            if not isinstance(name, str) or name not in names or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,64}', name):
                raise server.RequestError(400, 'Select one declared function by name')
            req['tools'] = [t for t in tools if t['function']['name'] == name]
        job = super().prepare(req)
        if selected:
            job['tool_names'] = SelectedTool([name])
            job['ids'].extend([self.ids['model'], *self.tokenize(name), self.ids['tool_json']])
        parts = [part for msg in req['messages'] if isinstance(msg.get('content'), list)
                 for part in msg['content'] if isinstance(part, dict) and part.get('type') in KINDS]
        if len(parts) > 8 or job['ids'].count(IMAGE) != len(parts):
            raise server.RequestError(400, 'Expected up to eight images with matching placeholders')
        images = [screenshot(part) for part in parts]
        counts = iter(rows * cols for rows, cols in map(grid, images))
        ids = []
        for token in job['ids']:
            if token == IMAGE:
                ids.extend([IMAGE] * next(counts))
            else:
                ids.append(token)
        remaining = self.args.context - len(ids)
        if remaining <= 0:
            raise server.RequestError(400, 'Prompt exceeds available context')
        job.update(ids=ids, images=images, max_tokens=min(job['max_tokens'], remaining))
        if len(images) == 1:
            job['label'] = labels.requested_label(original)
        return job

    def _run(self, job, emit, gone):
        images = job.get('images', [])
        if job.get('label'):
            point = labels.locate(images[0], job['label'])
            if point is not None:
                if gone():
                    raise server.ClientGone()
                emit('tool', {'id': 'call_' + uuid.uuid4().hex, 'type': 'function',
                              'function': {'name': 'click', 'arguments': json.dumps(point)}})
                server.log('grounding apple-vision: unique label')
                return {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0,
                        'grounding': 'apple-vision'}, 'tool_calls'
            server.log('grounding fallback: Inkling')
        cache = self.prompt_cache if job['use_cache'] else None
        if cache is not None:
            cache.fingerprints = tuple((im.size, hashlib.sha256(im.tobytes()).digest()) for im in images)
            # Skip only complete images covered by the matching snapshot.
            owner = cache._owner
            hit = (cache._match(job['ids'], self.drafter is not None)
                   if owner and owner[0] is self.m and owner[1] is self.drafter else None)
            if hit is not None:
                images = images[len(hit['images']):]
        if not images:
            return super()._run(job, emit, gone)
        features = mx.concatenate([encode(self.tower, im) for im in images])
        embed = self.m.embed
        offset = 0

        def multimodal(ids):
            # LAMQ prefills ordered list slices before the first draft or decode.
            nonlocal offset
            h = embed(ids)
            indices = np.flatnonzero(np.asarray(ids).reshape(-1) == IMAGE)
            if indices.size:
                end = offset + indices.size
                h[:, mx.array(indices, mx.int32), :] = features[offset:end].astype(h.dtype)
                offset = end
                if offset == features.shape[0]:
                    self.m.embed = embed
            return h

        self.m.embed = multimodal
        try:
            return super()._run(job, emit, gone)
        finally:
            self.m.embed = embed


if __name__ == '__main__':
    setting = os.environ.get('INKLING_DRAFT_WIDTH', '0')
    if setting not in ('0', '3', '4', '5', '6'):
        raise SystemExit('INKLING_DRAFT_WIDTH must be 0 (stock), 3, 4, 5 or 6')
    width = int(setting)
    # LAMQ imports the package-level entry point inside Engine._run.
    if width:
        inkling.stream_dspark = partial(decode, width=width)
    server.log(f'Greedy DSpark: linear {width}' if width else 'Greedy DSpark: stock')
    server.Engine = Inkling
    server.OutputParser = OutputParser
    server.normalize_messages = normalize_messages
    server.MAX_REQUEST_BYTES = 24 * 1024**2
    raise SystemExit(server.main(default_device='mlx'))
