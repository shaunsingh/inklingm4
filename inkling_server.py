"""Single-stream Inkling 2 Mini on Apple Silicon MLX + optional Optane prefix cache.

LookAtMyQuant 0.8.7 + MLX-VLM 0.8.5 BF16 vision + M4 8-core EAGLE-2 / Metal tuning.
Exposes OpenAI Chat Completions (/v1/chat/completions), OpenAI Responses (/v1/responses),
Anthropic Messages (/v1/messages), /v1/models, and /health on loopback HTTP. Never executes tools.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from runtime_mlx import inkling, lora_io, prompt_cache_disk, server
from runtime_mlx.inkling import PromptCache, fast_kernels, generate
from runtime_mlx.inkling.generate import _prefill, stream_dspark

import labels
from vendor.mlx_vlm.models.inkling2.vision import VisionModel

ROOT = Path(__file__).resolve().parent
OPTANE_MODELS = Path('/Volumes/AstraOptane/models')


def _default_models_dir() -> Path:
    env = os.environ.get('INKLING_MODELS')
    if env:
        return Path(env).expanduser()
    if (ROOT / 'models').is_dir():
        return ROOT / 'models'
    if OPTANE_MODELS.is_dir():
        return OPTANE_MODELS
    return ROOT / 'models'


MODELS = _default_models_dir()
IMAGE = 200054
KINDS = ('image', 'image_url', 'input_image')

_ORIG_NORMALIZE_TEXT = server.normalize_messages
_ORIG_REQUEST_TOOLS = server.request_tools
_ORIG_ANTHROPIC_TO_OAI = server.anthropic_to_openai
_ORIG_RESPONSES_TO_OAI = server.responses_to_openai

# Measured 8-core Apple M4 verify latency curves (ms, T=1..16) for Inkling-2-Mini 5.4GB + LoRA.
# Replaces LAMQ's M5 MPP constants (2.74x slope / 2.45ms draft) so EAGLE-2 picks optimal trees on M4.
M4_VERIFY_MS_SHORT = {
    1: 140.6, 2: 173.3, 3: 201.9, 4: 241.3, 5: 285.4, 6: 321.3, 7: 352.8, 8: 381.0,
    9: 429.5, 10: 448.3, 11: 468.6, 12: 492.9, 13: 526.7, 14: 554.5, 15: 574.4, 16: 662.2,
}
M4_VERIFY_MS_LONG = {
    1: 151.6, 2: 193.5, 3: 226.8, 4: 269.4, 5: 292.9, 6: 382.1, 7: 423.9, 8: 454.7,
    9: 502.8, 10: 535.4, 11: 565.4, 12: 590.8, 13: 620.2, 14: 655.7, 15: 685.8, 16: 773.7,
}
M4_EAGLE2_DRAFT_MS = 10.0
M4_EAGLE2_MAX_T = 8


# ---------------------------------------------------------------------------
# Protocol adapters (OpenAI Chat, OpenAI Responses, Anthropic Messages)
# ---------------------------------------------------------------------------


def normalize_messages(messages, **kwargs):
    # Let Inkling's own Jinja template delimit image parts in user and tool turns.
    normalized = _ORIG_NORMALIZE_TEXT(messages, **kwargs)
    for raw, msg in zip(messages, normalized, strict=True):
        parts = raw.get('content')
        if isinstance(parts, list) and any(isinstance(p, dict) and p.get('type') in KINDS for p in parts):
            msg['content'] = parts
    return normalized


def _extract_named_tool(choice: Any) -> str | None:
    if isinstance(choice, dict):
        ctype = choice.get('type')
        if ctype == 'function':
            fn = choice.get('function')
            if isinstance(fn, dict) and isinstance(fn.get('name'), str):
                return fn['name']
            if isinstance(choice.get('name'), str):
                return choice['name']
        elif ctype == 'tool' and isinstance(choice.get('name'), str):
            return choice['name']
    return None


def request_tools(req: dict) -> tuple[list, set[str]]:
    choice = req.get('tool_choice')
    if choice in (None, 'auto', 'none'):
        return _ORIG_REQUEST_TOOLS(req)
    normalized = dict(req, tool_choice='auto')
    tools, names = _ORIG_REQUEST_TOOLS(normalized)
    if choice in ('required', 'any') or (isinstance(choice, dict) and choice.get('type') in ('auto', 'any', 'required')):
        return tools, names
    if isinstance(choice, dict) and choice.get('type') == 'none':
        return [], set()
    target = _extract_named_tool(choice)
    if target is not None:
        if target not in names or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,128}', target):
            raise server.RequestError(400, f'tool_choice references undeclared function: {target!r}')
        return [t for t in tools if t['function']['name'] == target], {target}
    raise server.RequestError(400, f'unsupported tool_choice: {choice!r}')


def anthropic_to_openai(req: dict) -> dict:
    tc = req.get('tool_choice')
    forwarded_tc = None
    if isinstance(tc, dict) and tc.get('type') in ('any', 'tool'):
        req = dict(req)
        req.pop('tool_choice', None)
        forwarded_tc = 'required' if tc['type'] == 'any' else {'type': 'function', 'function': {'name': tc.get('name')}}
    oai = _ORIG_ANTHROPIC_TO_OAI(req)
    if forwarded_tc is not None:
        oai['tool_choice'] = forwarded_tc
    return oai


def _preserve_response_parts(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    out = []
    for p in content:
        if isinstance(p, str):
            out.append({'type': 'text', 'text': p})
        elif isinstance(p, dict):
            ptype = p.get('type')
            if ptype in (None, 'text', 'input_text', 'output_text'):
                out.append({'type': 'text', 'text': str(p.get('text', ''))})
            elif ptype in KINDS:
                out.append(p)
            else:
                out.append({'type': 'text', 'text': json.dumps(p, ensure_ascii=False)})
    return out


def responses_to_openai(req: dict) -> dict:
    if not isinstance(req, dict) or not isinstance(req.get('input'), list):
        return _ORIG_RESPONSES_TO_OAI(req)
    saved = {}
    marker = uuid.uuid4().hex
    sanitized = []
    for item in req['input']:
        if not isinstance(item, dict):
            sanitized.append(item)
            continue
        if item.get('type') == 'function_call_output' and isinstance(item.get('output'), list):
            parts = _preserve_response_parts(item['output'])
            if any(isinstance(p, dict) and p.get('type') in KINDS for p in parts):
                key = f'__{marker}_{len(saved)}__'
                saved[key] = parts
                sanitized.append(dict(item, output=key))
                continue
        content = item.get('content')
        if isinstance(content, list) and any(isinstance(p, dict) and p.get('type') in KINDS for p in content):
            key = f'__{marker}_{len(saved)}__'
            saved[key] = _preserve_response_parts(content)
            sanitized.append(dict(item, content=key))
            continue
        sanitized.append(item)
    if not saved:
        return _ORIG_RESPONSES_TO_OAI(req)
    oai = _ORIG_RESPONSES_TO_OAI(dict(req, input=sanitized))
    for msg in oai.get('messages', ()):
        c = msg.get('content')
        if isinstance(c, str) and c in saved:
            msg['content'] = saved[c]
    return oai


def _apply_extra_reasoning_kwargs(req: dict) -> dict:
    ctk = req.get('chat_template_kwargs')
    enable_thinking = req.get('enable_thinking')
    effort = req.get('reasoning_effort')
    if isinstance(ctk, dict):
        if effort is None and ctk.get('reasoning_effort') is not None:
            effort = ctk['reasoning_effort']
        if enable_thinking is None and ctk.get('enable_thinking') is not None:
            enable_thinking = ctk['enable_thinking']
    if effort is None and enable_thinking is False:
        effort = 'none'
    elif effort is None and enable_thinking is True:
        effort = 'low'
    if effort is not None and effort != req.get('reasoning_effort'):
        req = dict(req, reasoning_effort=effort)
    return req


# ---------------------------------------------------------------------------
# Vision & OpenUncensored LoRA
# ---------------------------------------------------------------------------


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
    # Zero-pad before /127.5 - 1 so padded borders normalize to exact -1.0 (not -1.0078).
    pixels = np.zeros((rows * 40, cols * 40, 3), np.float32)
    pixels[:im.height, :im.width] = np.asarray(im)
    pixels = pixels / 127.5 - 1.0
    patches = pixels.reshape(rows, 40, cols, 40, 3).transpose(0, 2, 1, 3, 4)
    result = tower(mx.array(patches.reshape(-1, 40, 40, 3)), image_grid_thw=[[1, rows, cols]])
    mx.eval(result)
    return result


def vision_tower(model_path: Path):
    config = json.loads((model_path / 'config.json').read_text())['vision_config']
    tower = VisionModel(SimpleNamespace(num_channels=3, rope_theta=10000., **config))
    weights = mx.load(str(model_path / 'vision_bf16.safetensors'))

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


def attach(model, adapter_dir: Path | None = None):
    # Original Inkling wo_ud corresponds to the output linear, not the gate.
    src = adapter_dir or (MODELS / 'adapter')
    adapter = lora_io.load_adapter(src)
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


# ---------------------------------------------------------------------------
# M4 8-core EAGLE-2 & Metal kernel acceleration
# ---------------------------------------------------------------------------


def m4_verify_ms_for_ctx(ctx_len: int, *, max_T: int = 16) -> dict[int, float]:
    w = max(0.0, min(1.0, (float(ctx_len) - 64.0) / 2000.0))
    hi = max(8, min(16, int(max_T)))
    return {T: M4_VERIFY_MS_SHORT[T] * (1.0 - w) + M4_VERIFY_MS_LONG[T] * w for T in range(1, hi + 1)}


def install_m4_8core_accel() -> bool:
    """Calibrate EAGLE-2 cost model & prefill dequant threadgroups for 8-core Apple M4."""
    if os.environ.get('INKLING_M4_ACCEL') == '0' or not fast_kernels._is_m4():
        return False

    # 1. Calibrate EAGLE-2 Bayes subtree selector to actual 8-core M4 latency & cap max_T=8.
    generate.m5_verify_ms_for_ctx = m4_verify_ms_for_ctx
    generate.M5_EAGLE2_DRAFT_MS = M4_EAGLE2_DRAFT_MS
    generate.M5_EAGLE2_DRAFT_MS_BY_BUCKETS = {k: M4_EAGLE2_DRAFT_MS for k in range(1, 9)}

    orig_e2 = generate._stream_dspark_eagle2
    if not getattr(orig_e2, '_m4_calibrated', False):
        def _m4_e2(*args, max_T=M4_EAGLE2_MAX_T, **kwargs):
            return orig_e2(*args, max_T=min(int(max_T), M4_EAGLE2_MAX_T), **kwargs)

        _m4_e2._m4_calibrated = True  # type: ignore[attr-defined]
        generate._stream_dspark_eagle2 = _m4_e2

    # 2. Align DenseStage.dequant_f16 threadgroup count to 3x8=24 (instead of 10-core M4 default 10).
    orig_dq = fast_kernels.DenseStage.dequant_f16
    if not getattr(orig_dq, '_m4_8core', False):
        def _dq_8core(self, ntg: int | None = None):
            return orig_dq(self, ntg=24 if ntg is None else ntg)

        _dq_8core._m4_8core = True  # type: ignore[attr-defined]
        fast_kernels.DenseStage.dequant_f16 = _dq_8core

    return True


def decode(model, drafter, ids, *, width, **options):
    """Use narrow linear verification only for greedy single-stream requests."""
    if width and options['temp'] == 0:
        options.update(draft_len=width, ngram=True, ngram_max_draft=8)
    return stream_dspark(model, drafter, ids, **options)


# ---------------------------------------------------------------------------
# Image-aware prefix cache with optional disk persistence
# ---------------------------------------------------------------------------


def _fp_to_json(fps: tuple) -> list[list[Any]]:
    return [[int(sz[0]), int(sz[1]), dig.hex()] for sz, dig in fps]


def _fp_from_json(raw: list[list[Any]]) -> tuple:
    return tuple(((int(w), int(h)), bytes.fromhex(hx)) for w, h, hx in raw)


def _artifact_tag(model: Path, adapter: Path, drafter: str | None) -> str:
    """Invalidate persisted KV on model, adapter or drafter replacement."""
    files = [p for folder in (model, adapter) for p in folder.iterdir() if p.is_file()]
    if drafter:
        files.append(Path(drafter))
    digest = hashlib.sha256()
    for path in sorted(files):
        stat = path.stat()
        digest.update(f'{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()

def _inkling_model_key(m: Any, drafter: Any, adapter_tag: str = 'openuncensored-20') -> str:
    cfg = getattr(m, 'cfg', None)
    kv = getattr(cfg, 'global_kv_mode', 'fp16')
    codec = getattr(getattr(m, 'lm_head', None), 'codec', 'full')
    pdir = str(getattr(m, 'packed_dir', 'unknown'))
    return hashlib.sha256(
        f'inkling|{pdir}|kv={kv}|codec={codec}|draft={drafter is not None}|ad={adapter_tag}'.encode()
    ).hexdigest()[:20]


def _global_capacity(current: int, need: int) -> int:
    """Keep small allocations geometric, but avoid a 16K-token jump on a 16 GB Mac."""
    aligned = (need + 255) // 256 * 256
    return max(aligned, current + min(current, 2048))


class PrefillMonitor:
    """Per-request hook for the serialized MLX state-only forwards, before each chunk."""

    def __init__(self, forward, total, gone):
        self.forward = forward
        self.total = total
        self.gone = gone
        self.last_log = None

    def __call__(self, ids, *, cache, **kwargs):
        if self.gone is not None and self.gone():
            raise server.ClientGone()
        if cache.cfg.global_kv_mode == 'fp16':
            # Instance only. Inkling2Cache.clone copies this allocation policy.
            cache._grow_cap = _global_capacity
        now = time.monotonic()
        if self.total >= 4096 and (self.last_log is None or now - self.last_log >= 15):
            server.log(f'prefill {cache.seq_len}/{self.total} tok | active {mx.get_active_memory()/1e9:.2f} GB')
            self.last_log = now
        return self.forward(ids, cache=cache, **kwargs)


class ImageCache(PromptCache):
    """Require both token and image identity for each cached prefix.

    With prefix_only, persist a single 3,840-token opening text checkpoint.
    With full disk caching, keep one rolling entry in RAM and up to eight
    image-aware snapshots on disk.
    """
    fingerprints: tuple = ()
    # Droid shared 3,892 to 4,220 tokens across fresh launches. Round down to 256.
    prefix_size = 3840
    # Bound the extra KV state to six prefill chunks, even on long transcripts.
    image_prefix_limit = 6144
    prefix = None
    frame = None

    def __init__(self, max_entries: int = 1, min_tokens: int = 256,
                 cache_dir: str | Path | None = None, max_disk_entries: int = 8,
                 prefix_only: bool = False, model_tag: str = 'openuncensored-20'):
        super().__init__(max_entries=max_entries, min_tokens=min_tokens)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.prefix_only = prefix_only
        self.allow_prefix_write = False
        self.model_tag = model_tag
        self.max_disk_entries = 1 if prefix_only else max(1, int(max_disk_entries))
        self._disk_index: dict[str, dict[str, Any]] = {}
        self._model_key: str | None = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = self.cache_dir.lstat()
            if self.cache_dir.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError('Use a private prompt cache directory (mode 0700)')
            self._load_disk_index()

    def _meta_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f'ink_{eid}.meta.json'

    def _tensor_path(self, eid: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f'ink_{eid}.safetensors'

    def _load_disk_index(self) -> None:
        self._disk_index.clear()
        if self.cache_dir is None:
            return
        for mp in sorted(self.cache_dir.glob('ink_*.meta.json')):
            if mp.is_symlink() or not mp.is_file():
                continue
            try:
                meta = json.loads(mp.read_text())
                eid = meta['id']
                if not re.fullmatch(r'[a-f0-9]{12}', eid) or mp != self._meta_path(eid):
                    continue
                path = self._tensor_path(eid)
                if (meta.get('version') != 1 or path.is_symlink() or not path.is_file()
                        or path.stat().st_size != meta['bytes'] or not isinstance(meta['tokens'], list)
                        or not isinstance(meta['model_key'], str) or type(meta['drafting']) is not bool
                        or not isinstance(meta['used_at'], (int, float))):
                    continue
                if self.prefix_only and (meta['kind'] != 'prefix' or meta.get('images')
                                         or len(meta['tokens']) != self.prefix_size or IMAGE in meta['tokens']):
                    continue
                meta['_images'] = _fp_from_json(meta.get('images', []))
                self._disk_index[eid] = meta
            except Exception:
                continue

    def _save_disk(self, kind: str, tokens: list[int], cache_obj: Any, drafter_state: dict | None,
                   images: tuple, drafting: bool) -> None:
        if self.cache_dir is None or self._model_key is None or len(tokens) < self.min_tokens:
            return
        if self.prefix_only and (not self.allow_prefix_write or kind != 'prefix' or images
                                 or len(tokens) != self.prefix_size or IMAGE in tokens):
            return
        # Deduplicate identical (model_key, drafting, tokens, images) entries on disk.
        for eid, m in list(self._disk_index.items()):
            if (m['model_key'] == self._model_key and bool(m['drafting']) == drafting
                    and m['tokens'] == tokens and m['_images'] == images):
                m['used_at'] = time.time()
                return
        try:
            tensors, fields = prompt_cache_disk._serialize_mlx_snapshot(cache_obj, drafter_state)
        except Exception:
            return
        eid = uuid.uuid4().hex[:12]
        tpath = self._tensor_path(eid)
        try:
            size = prompt_cache_disk._atomic_save_mlx(tpath, tensors)
        except (OSError, RuntimeError) as exc:
            server.log(f'Skipping disk checkpoint: {type(exc).__name__}')
            return
        del tensors
        meta = {
            'version': 1,
            'id': eid,
            'kind': kind,
            'model_key': self._model_key,
            'drafting': drafting,
            'tokens': list(tokens),
            'images': _fp_to_json(images),
            'bytes': size,
            'used_at': time.time(),
            **fields,
        }
        try:
            prompt_cache_disk._atomic_write_json(self._meta_path(eid), meta)
        except OSError as exc:
            server.log(f'Skipping disk metadata: {type(exc).__name__}')
            tpath.unlink(missing_ok=True)
            return
        meta['_images'] = images
        self._disk_index[eid] = meta
        self._evict_disk()

    def _evict_disk(self) -> None:
        while len(self._disk_index) > self.max_disk_entries:
            # Prefer retaining 'prefix' checkpoints (Droid system prompt) over older rolling turns.
            victim_id = min(
                self._disk_index,
                key=lambda k: (1 if self._disk_index[k].get('kind') == 'prefix' else 0,
                               float(self._disk_index[k].get('used_at', 0.0))),
            )
            self._disk_index.pop(victim_id, None)
            for p in (self._meta_path(victim_id), self._tensor_path(victim_id)):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _match_disk(self, ids: list[int], drafting: bool) -> dict[str, Any] | None:
        if self.cache_dir is None or self._model_key is None:
            return None
        best = None
        for meta in self._disk_index.values():
            if meta.get('model_key') != self._model_key or bool(meta.get('drafting')) != drafting:
                continue
            saved = meta['_images']
            if meta.get('kind') == 'frame' and len(self.fingerprints) != 1:
                continue
            toks = meta['tokens']
            n = len(toks)
            if n < len(ids) and (best is None or n > len(best['tokens'])):
                if ids[:n] == toks and saved == self.fingerprints[:len(saved)]:
                    best = meta
        return best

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
            # Short header followed by one screenshot: reuse all its patches across new questions.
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
        if self.cache_dir is not None and self._model_key is not None:
            for meta in self._disk_index.values():
                if (meta.get('model_key') == self._model_key and meta.get('kind') == 'prefix'
                        and len(meta['tokens']) >= n and meta['tokens'][:n] == ids[:n]
                        and len(meta['tokens']) > n):
                    return n, ()
        return min(boundary, self.image_prefix_limit), ()

    def _match(self, ids, drafting):
        # Multiple rolling entries can have identical tokens but different pixels.
        # Restrict single-frame shortcut to single-image requests; multi-image uses rolling/text prefix.
        frame = self.frame if len(self.fingerprints) == 1 else None
        best = None
        for entry in (*self._entries, frame, self.prefix):
            if entry is None or (entry['drafter'] is not None) != drafting:
                continue
            n = len(entry['tokens'])
            saved = entry['images']
            if n < len(ids) and ids[:n] == entry['tokens'] and saved == self.fingerprints[:len(saved)]:
                if best is None or n > len(best['tokens']):
                    best = entry
        disk_meta = self._match_disk(ids, drafting)
        if disk_meta is not None and (best is None or len(disk_meta['tokens']) > len(best['tokens'])):
            return {'_disk': disk_meta, 'tokens': disk_meta['tokens'], 'images': disk_meta['_images'],
                    'drafter': True if drafting else None}
        return best

    def lookup(self, m, ids, drafting):
        # Restore before skipping vision. A missing/corrupt file is a cache miss.
        while True:
            hit = self._match(ids, drafting)
            if hit is None or '_disk' not in hit:
                return hit
            meta = hit['_disk']
            try:
                entry = self._materialize_disk_entry(m, meta)
            except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
                self._disk_index.pop(meta['id'], None)
                server.log(f'Ignoring unreadable prompt checkpoint: {type(exc).__name__}')
                continue
            self._clock += 1
            entry['used'] = self._clock
            if self.prefix_only:
                self.prefix = entry
            else:
                self._entries = [entry]
            return entry

    def _materialize_disk_entry(self, m: Any, disk_meta: dict[str, Any]) -> dict[str, Any]:
        tpath = self._tensor_path(disk_meta['id'])
        cache_obj, drafter_state = prompt_cache_disk._restore_mlx_chain(m, [(disk_meta, tpath)])
        disk_meta['used_at'] = time.time()
        return {
            'tokens': disk_meta['tokens'],
            'cache': cache_obj,
            'images': disk_meta['_images'],
            'drafter': drafter_state,
        }

    def _extend_rolling(self, m, ids, *, ordered, prefill_chunk=generate.PREFILL_CHUNK,
                        drafter=None, tap_visits=()):
        """Consume the sole FP16 rolling state rather than cloning it before a long append."""
        # Remove it before mutation: an interrupted extension cannot be reused as its old prefix.
        entry = self._entries.pop()
        start = len(entry['tokens'])
        state = entry['cache']
        if drafter is not None:
            drafter.restore_context(entry['drafter'])
        del entry
        options = dict(prefill_chunk=prefill_chunk, tap_visits=tap_visits, drafter=drafter)
        _, state, taps, pos = _prefill(m, ids[start:-1], state, ordered=False, output_head=False,
                                      pos0=start, **options)
        if drafter is not None:
            drafter.push_context(taps, start_pos=pos)
        self._store(ids[:-1], state, drafter)
        # The last prompt token and speculative decoding use the working copy, never the snapshot.
        result = _prefill(m, ids[-1:], state, ordered=ordered, pos0=len(ids) - 1, **options)
        return (*result, start)

    def prefill(self, m, prompt_ids, **kwargs):
        kwargs.setdefault('prefill_chunk', generate.PREFILL_CHUNK)
        ids = list(prompt_ids)
        draft = kwargs.get('drafter')
        drafting = draft is not None
        if self._owner is None or self._owner[0] is not m or self._owner[1] is not draft:
            self.clear()
            self._owner = (m, draft)
            self._model_key = _inkling_model_key(m, draft, self.model_tag)
        if self.max_entries < 1:
            return super().prefill(m, ids, **kwargs)

        hit = self.lookup(m, ids, drafting)
        if (self.max_entries == 1 and self._entries and len(self._entries[0]['tokens']) >= 8192
                and (self.cache_dir is None or self.prefix_only)
                and getattr(getattr(m, 'cfg', None), 'global_kv_mode', None) == 'fp16'):
            if hit is None and len(ids) < self.prefix_size:
                # A small unrelated request (e.g. a title) needn't evict a long tool loop.
                return generate._prefill_prompt(m, ids, prompt_cache=None, **kwargs)
            if hit is not self._entries[0]:
                # This request will replace the rolling slot. Avoid overlapping the two.
                self._entries.clear()
            elif hit is not self.prefix and hit is not self.frame and len(hit['tokens']) < len(ids) - 1:
                del hit
                return self._extend_rolling(m, ids, **kwargs)
        if hit is not None:
            hit_len = len(hit['tokens'])
            # A longer pre-image checkpoint helps on the next changed screenshot.
            if self.cache_dir is not None and IMAGE in ids:
                boundary = ids.index(IMAGE)
                n_up = min(boundary, self.image_prefix_limit)
                if boundary >= 256 and hit_len < n_up < len(ids) - 1:
                    cache_up = hit['cache'].clone()
                    if draft is not None:
                        draft.restore_context(hit['drafter'])
                    _, state_up, taps_up, start_up = _prefill(
                        m, ids[hit_len:n_up], cache_up, ordered=False, output_head=False,
                        prefill_chunk=kwargs['prefill_chunk'], tap_visits=kwargs.get('tap_visits', ()),
                        drafter=draft, pos0=hit_len)
                    if draft is not None:
                        draft.push_context(taps_up, start_pos=start_up)
                    if hasattr(state_up, 'state') and isinstance(state_up.state, (list, tuple)):
                        mx.eval(*state_up.state)
                    dstate_up = draft.context_state() if draft is not None else None
                    self._save_disk('prefix', ids[:n_up], state_up, dstate_up, (), drafting)
                    self._clock += 1
                    self._entries = [dict(tokens=list(ids[:n_up]), cache=state_up, images=(),
                                          drafter=dstate_up, used=self._clock)]
                    if self.prefix_only:
                        self.prefix = self._entries[0]
                    result = super().prefill(m, ids, **kwargs)
                    return (*result[:-1], hit_len)
            return super().prefill(m, ids, **kwargs)

        self.frame = None
        n, images = self._checkpoint(ids)
        if not n or len(ids) <= n + 1:
            return super().prefill(m, ids, **kwargs)

        if not images:
            self.prefix = None
        if draft is not None:
            draft.reset()
        _, state, taps, start = _prefill(
            m, ids[:n], m.make_cache(), ordered=False, output_head=False,
            prefill_chunk=kwargs['prefill_chunk'], tap_visits=kwargs.get('tap_visits', ()), drafter=draft)
        if draft is not None:
            draft.push_context(taps, start_pos=start)
        if hasattr(state, 'state') and isinstance(state.state, (list, tuple)):
            mx.eval(*state.state)
        dstate = draft.context_state() if draft is not None else None
        snapshot = dict(tokens=list(ids[:n]), cache=state, images=images, drafter=dstate)
        if self.cache_dir is not None:
            self._save_disk('frame' if images else 'prefix', snapshot['tokens'], state, dstate, images, drafting)
        if self.cache_dir is not None and not self.prefix_only:
            self._clock += 1
            snapshot['used'] = self._clock
            self._entries = [snapshot]
        else:
            if images:
                self.frame = snapshot
            else:
                self.prefix = snapshot
        # Same-request checkpoint prefill does not count as a hit in API usage.
        result = super().prefill(m, ids, **kwargs)
        return (*result[:-1], 0)

    def _store(self, tokens, cache, drafter):
        super()._store(tokens, cache, drafter)
        if self._entries and self._entries[0]['tokens'] == tokens:
            self._entries[0]['images'] = self.fingerprints
            if self.cache_dir is not None and not self.prefix_only:
                self._save_disk(
                    'rolling',
                    tokens,
                    self._entries[0]['cache'],
                    self._entries[0]['drafter'],
                    self.fingerprints,
                    drafter is not None,
                )


# ---------------------------------------------------------------------------
# Tool output parser & Engine
# ---------------------------------------------------------------------------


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


class Inkling(server.Engine):
    cache_mib = 256

    def _load(self, args):
        if args.max_batch != 1:
            raise ValueError('Image embedding requires single-stream inference')
        self._prepare_lock = threading.Lock()
        self._gpu_lock = threading.Lock()

        # Budget for the model, drafter and BF16 vision within the device limit.
        limit = mx.device_info()['max_recommended_working_set_size']
        resident = min(limit, 9_500_000_000 if '89' in args.model else 7_200_000_000)
        mx.set_wired_limit(resident)
        mx.set_cache_limit(self.cache_mib * 1024**2)
        server.log(f'Metal resident limit {resident/1e9:.2f} GB of {limit/1e9:.2f} GB, '
                   f'MLX allocation cache {self.cache_mib} MiB')

        if install_m4_8core_accel():
            server.log(f'M4 8-core accel enabled (EAGLE-2 calibrated max_T={M4_EAGLE2_MAX_T}, draft_ms={M4_EAGLE2_DRAFT_MS}, dequant ntg=24)')

        # Handle disk prompt cache ourselves with image-fingerprint validation.
        disk_cache_dir = getattr(args, 'prompt_cache_dir', None)
        args_for_super = args
        if disk_cache_dir:
            args_for_super = SimpleNamespace(**vars(args))
            args_for_super.prompt_cache_dir = None

        super()._load(args_for_super)
        adapter = Path(args.model).parent / 'adapter'
        if not adapter.is_dir():
            adapter = MODELS / 'adapter'
        # Bound admission separately from single-stream GPU execution.
        self.max_concurrent = max(1, int(getattr(args, 'max_queue', 4)))
        if args.prompt_cache:
            self.prompt_cache = ImageCache(
                max_entries=max(1, int(args.prompt_cache)),
                cache_dir=disk_cache_dir,
                prefix_only=getattr(args, 'persist_prefix_only', False),
                model_tag=_artifact_tag(Path(args.model), adapter, args.drafter) if disk_cache_dir else 'ram',
            )
            if disk_cache_dir:
                n_existing = len(self.prompt_cache._disk_index)
                server.log(f'Prompt cache at {disk_cache_dir} ({n_existing} warm entries)')
        attach(self.m, adapter)
        self.tower = vision_tower(Path(args.model))
        server.log(f'BF16 vision loaded. MLX active {mx.get_active_memory()/1e9:.2f} GB')

    def prepare(self, req):
        lock = getattr(self, '_prepare_lock', None)
        if lock is None:
            return self._prepare_unlocked(req)
        with lock:
            return self._prepare_unlocked(req)

    def _prepare_unlocked(self, req):
        req = _apply_extra_reasoning_kwargs(req)
        model_id = self.args.model_id or Path(self.args.model).name
        if req.get('model', model_id) != model_id:
            raise server.RequestError(409, f'Active model is {model_id}', 'model_changed')
        original = req
        choice = req.get('tool_choice')
        selected_name = None
        if choice == 'required' or (isinstance(choice, dict) and choice.get('type') in ('any', 'required')):
            # Preserve Inkling's thinking channel; forcing a prefilled tool header degrades grounding.
            req = dict(req, tool_choice='auto')
            tools, names = server.request_tools(req)
            if not names:
                raise server.RequestError(400, 'tool_choice requires at least one declared tool')
            req['tools'] = tools
        elif isinstance(choice, dict) and choice.get('type') in ('function', 'tool'):
            req = dict(req, tool_choice='auto')
            tools, names = server.request_tools(req)
            name = _extract_named_tool(choice)
            if not isinstance(name, str) or name not in names or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,64}', name):
                raise server.RequestError(400, 'Select one declared function by name')
            selected_name = name
            req['tools'] = [t for t in tools if t['function']['name'] == name]

        job = super().prepare(req)
        if selected_name is not None:
            job['tool_names'] = SelectedTool([selected_name])
            job['ids'].extend([self.ids['model'], *self.tokenize(selected_name), self.ids['tool_json']])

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
        job['opening_text'] = not images and all(
            msg.get('role') in ('system', 'developer', 'user') for msg in req['messages'])
        if len(images) == 1:
            job['label'] = labels.requested_label(original)
        return job

    def _run(self, job, emit, gone):
        lock = getattr(self, '_gpu_lock', None)
        if lock is None:
            return self._run_locked(job, emit, gone)
        while not lock.acquire(timeout=0.25):
            if gone():
                raise server.ClientGone()
        try:
            forward = self.m.forward_prefill_chunk
            self.m.forward_prefill_chunk = PrefillMonitor(forward, len(job['ids']), gone)
            try:
                return self._run_locked(job, emit, gone)
            finally:
                self.m.forward_prefill_chunk = forward
                # The reusable drafter state is already saved with its matching prompt snapshot.
                if self.drafter is not None:
                    self.drafter.reset()
        finally:
            try:
                mx.clear_cache()
            finally:
                lock.release()

    def _run_locked(self, job, emit, gone):
        if gone is not None and gone():
            raise server.ClientGone()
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
            cache.allow_prefix_write = job.get('opening_text', False)
            cache.fingerprints = tuple((im.size, hashlib.sha256(im.tobytes()).digest()) for im in images)
            # Set the model key before checking disk hits on cold boot.
            if getattr(cache, '_owner', None) is None:
                cache._owner = (self.m, self.drafter)
                cache._model_key = _inkling_model_key(self.m, self.drafter, cache.model_tag)
            # Skip only complete images covered by the matching snapshot.
            owner = cache._owner
            hit = (cache.lookup(self.m, job['ids'], self.drafter is not None)
                   if owner and owner[0] is self.m and owner[1] is self.drafter else None)
            if hit is not None:
                images = images[len(hit['images']):]
            del hit  # Don't pin the previous turn throughout prefill and decoding.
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


def main(argv: list[str] | None = None) -> int:
    import argparse
    setting = os.environ.get('INKLING_DRAFT_WIDTH', '0')
    if setting not in ('0', '3', '4', '5', '6'):
        raise SystemExit('INKLING_DRAFT_WIDTH must be 0 (EAGLE-2), 3, 4, 5 or 6')
    width = int(setting)
    if width:
        inkling.stream_dspark = partial(decode, width=width)
    server.log(f'Greedy DSpark: linear {width}' if width else 'Greedy DSpark: EAGLE-2')

    server.Engine = Inkling
    server.OutputParser = OutputParser
    server.normalize_messages = normalize_messages
    server.request_tools = request_tools
    server.anthropic_to_openai = anthropic_to_openai
    server.responses_to_openai = responses_to_openai
    server.MAX_REQUEST_BYTES = 24 * 1024**2

    p = argparse.ArgumentParser(prog='inkling-serve', description='Local Inkling-2-Mini server on Apple Silicon MLX')
    server.add_serve_args(p)
    p.add_argument('--max-queue', type=int, default=4, help='Max queued concurrent requests before HTTP 503')
    p.add_argument('--persist-prefix-only', action='store_true',
                   help='Persist just one opening text prefix, keeping images and rolling turns in RAM')
    p.add_argument('--exit-zero-if-unmounted', action='store_true',
                   help='Exit 0 if /Volumes/... model path is not mounted (for launchd StartOnMount)')
    p.set_defaults(device='mlx')
    args = p.parse_args(argv)
    if args.exit_zero_if_unmounted and args.model.startswith('/Volumes/') and not Path(args.model).exists():
        server.log(f'Waiting for volume to mount ({args.model})')
        return 0
    return server.serve(args)


if __name__ == '__main__':
    raise SystemExit(main())
