"""Exercise Inkling's actual tokenizer and tool grammar without loading weights."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
from labels import CLICK, center, requested_label
import inkling_server
from inkling_server import (
    IMAGE,
    MODELS,
    ImageCache,
    Inkling,
    OutputParser,
    decode,
    encode,
    m4_verify_ms_for_ctx,
    server,
)


class DraftPolicy(unittest.TestCase):
    @patch('inkling_server.stream_dspark')
    def test_width_applies_only_to_greedy_requests(self, stream):
        cache = object()
        for width, temp in [(4, 0.7), (0, 0), (4, 0)]:
            with self.subTest(width=width, temp=temp):
                decode('model', 'draft', [7], width=width, temp=temp, prompt_cache=cache)
                options = stream.call_args.kwargs
                self.assertIs(options['prompt_cache'], cache)
                self.assertEqual(options['temp'], temp)
                if width and not temp:
                    self.assertEqual(options['draft_len'], width)
                    self.assertTrue(options['ngram'])
                else:
                    self.assertNotIn('draft_len', options)
                    self.assertNotIn('ngram', options)


class Frames(unittest.TestCase):
    tok = Tokenizer.from_file(str(MODELS / 'inkling' / 'tokenizer.json'))

    def parse(self, text):
        ids = {k: self.tok.token_to_id(v) for k, v in server.SPECIAL.items()}
        parser = OutputParser(self.tok, ids, {'click'})
        events = []
        for token in self.tok.encode(text, add_special_tokens=False).ids:
            events.extend(parser.feed(token))
        return events + parser.close()

    def test_frames(self):
        args = {'x': 722, 'y': 610}
        body = json.dumps({'name': 'click', 'args': args})
        for prefix in ('', '<|message_model|>', '<|message_model|><|content_text|>'):
            events = self.parse(prefix + 'click<|content_invoke_tool_json|>' + body + '<|end_message|>')
            self.assertEqual(len(events), 1)
            kind, call = events[0]
            self.assertEqual(kind, 'tool')
            self.assertEqual(json.loads(call['function']['arguments']), args)

    def test_plain_text(self):
        for text in ('cl', 'click', 'click here', 'click {"x": 80}'):
            events = self.parse('<|message_model|><|content_text|>' + text)
            self.assertEqual(''.join(v for k, v in events if k == 'content'), text)

    def test_mismatched_tool(self):
        self.assertFalse(self.parse('click<|content_invoke_tool_json|>{"name":"other","args":{}}<|end_message|>'))


class LongPrefill(unittest.TestCase):
    def test_global_slot_growth_and_values(self):
        from runtime_mlx.inkling.model import Inkling2Cache
        cfg = SimpleNamespace(total_visits=1, use_fast_metal=True, sliding_window_size=1024,
                              global_kv_mode='fp16', global_kv_plan=None)
        # Run real MLX KV operations for a single global slot, without loading weights.
        def append(ids, *, cache):
            block = mx.broadcast_to(mx.array(ids, mx.float16)[None, None, :, None], (2, 8, len(ids), 128))
            cache.update_kv_f16(0, block, is_sliding=False)
            cache.seq_len += len(ids)
            return None, cache

        model = SimpleNamespace(cfg=cfg, make_cache=lambda: Inkling2Cache(cfg), forward_argmax=append)
        cache = ImageCache(prefix_only=True)
        ids = [i % 127 for i in range(27755)]

        def run(tokens, reused, **options):
            _, state, _, _, hit = cache.prefill(model, tokens, ordered=False, **options)
            self.assertEqual(hit, reused)
            self.assertEqual(state.kv_len, [len(tokens)])
            self.assertEqual(state.kv_f16[0][0, 0, :len(tokens), 0].tolist(), tokens)
            return state.kv_bytes() // 1024**2

        stock = run(ids[:17565], 0, prefill_chunk=1024), run(ids, 17564, prefill_chunk=1024)
        cache.clear()
        model.forward_prefill_chunk = inkling_server.PrefillMonitor(append, len(ids), lambda: False)
        with patch.object(server, 'log'):
            first = run(ids[:17565], 0, prefill_chunk=1024)
            run([3] * 1221, 0)
            extended = run(ids, 17564, prefill_chunk=1024)
            self.assertEqual((first, extended), (72, 112))
            self.assertLess(first, stock[0])
            self.assertLess(extended, stock[1])
            self.assertEqual(run(ids, 27754), 112)
            run(ids[:5000] + [7] * 5000, 3840)

    def test_append_handoff_and_interrupted_turn(self):
        cache = ImageCache(prefix_only=True)
        model = SimpleNamespace(cfg=SimpleNamespace(global_kv_mode='fp16'))
        draft = Mock()
        cache._owner = (model, draft)
        original = [1] * 8200
        cache._store(original, Mock(), draft)
        previous = cache._entries[0]
        ids = original + [2, 3, 4]
        state = previous['cache']
        with patch('inkling_server._prefill', return_value=(None, state, 'taps', 8200)) as step:
            result = cache.prefill(model, ids, ordered=False, prefill_chunk=1024, drafter=draft)
        self.assertEqual(result[-1], 8200)
        self.assertIs(step.call_args_list[0].args[2], state)
        self.assertEqual([call.args[1] for call in step.call_args_list], [[2, 3], [4]])
        draft.restore_context.assert_called_once_with(previous['drafter'])
        draft.push_context.assert_called_once_with('taps', start_pos=8200)
        self.assertIsNot(cache._match(ids, True)['cache'], state)
        with patch('inkling_server._prefill', side_effect=server.ClientGone):
            with self.assertRaises(server.ClientGone):
                cache.prefill(model, ids + [5], ordered=False, prefill_chunk=1024, drafter=draft)
        self.assertIsNone(cache._match(ids, True))

    def test_disconnect_between_chunks_releases_gpu_and_draft(self):
        engine = object.__new__(Inkling)
        engine._gpu_lock = threading.Lock()
        forward = Mock()
        engine.m = SimpleNamespace(forward_prefill_chunk=forward)
        engine.drafter = Mock()
        engine._run_locked = lambda *args: engine.m.forward_prefill_chunk([1], cache=None)
        with self.assertRaises(server.ClientGone):
            engine._run({'ids': [1]}, None, lambda: True)
        forward.assert_not_called()
        self.assertIs(engine.m.forward_prefill_chunk, forward)
        engine.drafter.reset.assert_called_once()
        self.assertFalse(engine._gpu_lock.locked())


class ScreenshotPrefixes(unittest.TestCase):
    def test_exact_checkpoint_and_rolling_cache(self):
        cache = ImageCache(max_entries=1, min_tokens=1)
        cache.prefix_size = 3
        model, draft = Mock(), Mock()
        result = (None, Mock(), None, 0)
        with patch('runtime_mlx.inkling.generate._prefill', return_value=result), \
                patch('inkling_server._prefill', return_value=result):
            def run(ids, frame, drafter=draft):
                cache.fingerprints = (((40, 40), frame),) if IMAGE in ids else ()
                return cache.prefill(model, ids, prefill_chunk=3, ordered=False, drafter=drafter)[-1]

            a = [1, 2, 3, 4, 5, 6]
            b = [1, 2, 3, 7, IMAGE, 5, 6]
            self.assertEqual(run(a, b'left'), 0)
            self.assertEqual(run(b, b'left'), 3)
            self.assertEqual(run(b, b'right'), 3)
            self.assertEqual(run(b + [8], b'right'), 6)
            self.assertEqual(run(a, b'left', Mock()), 0)
            self.assertEqual(run([1, 9, 3, 4, IMAGE, 5, 6], b'left'), 0)
            cache.clear()
            self.assertEqual(run([1, IMAGE, 2, 3, 4, 5], b'left'), 0)
            self.assertIsNone(cache.prefix)

    def test_pre_image_checkpoint(self):
        cache = ImageCache(max_entries=1)
        model, draft = Mock(), Mock()
        result = (None, Mock(), None, 0)
        with patch('runtime_mlx.inkling.generate._prefill', return_value=result), \
                patch('inkling_server._prefill', return_value=result):
            def run(text, frame):
                ids = text + [IMAGE, IMAGE, 7, 8]
                cache.fingerprints = (((80, 40), frame),)
                return cache.prefill(model, ids, prefill_chunk=1024, ordered=False, drafter=draft)[-1]

            for size in (512, 5300, 8000):
                cache.clear()
                text = [1] * size
                self.assertEqual(run(text, b'left'), 0)
                self.assertEqual(run(text, b'right'), min(size, cache.image_prefix_limit))
                self.assertEqual(run(text, b'right'), size + 3)
            cache.clear()
            self.assertEqual(run([1] * 5000, b'left'), 0)
            self.assertEqual(run([1] * 4000 + [2], b'left'), 0)
            self.assertEqual(run([1] * 4000 + [3], b'right'), cache.prefix_size)

    def test_new_question_after_same_frame(self):
        cache = ImageCache(max_entries=1)
        model, draft = Mock(), Mock()
        result = (None, Mock(), None, 0)
        header = [1] * 100
        patches = [IMAGE] * 200
        with patch('runtime_mlx.inkling.generate._prefill', return_value=result), \
                patch('inkling_server._prefill', return_value=result):
            def ask(question, pixels=b'a', size=(800, 400), drafter=draft):
                cache.fingerprints = ((size, pixels),)
                ids = header + patches + [2, question, 4]
                return cache.prefill(model, ids, prefill_chunk=1024, ordered=False, drafter=drafter)[-1]

            self.assertEqual(ask(10), 0)
            self.assertEqual(ask(11), 300)
            self.assertEqual(ask(11), 302)
            cache.fingerprints += (((800, 400), b'b'),)
            history = header + patches + [2, 12, 4] + patches + [5]
            self.assertIsNone(cache._match(history, True))
            self.assertEqual(ask(12, b'b'), 0)
            self.assertEqual(ask(13, b'b', (400, 800)), 0)
            self.assertEqual(ask(14, b'b', (400, 800), Mock()), 0)
            cache.clear()
            self.assertEqual(ask(15), 0)
            header[0] = 9
            self.assertEqual(ask(16), 0)

    def test_shared_text_with_changed_screenshot_and_drafter(self):
        cache = ImageCache(max_entries=1, min_tokens=1)
        model, draft = Mock(), Mock()
        ids = [1, 2, 3, 4, IMAGE, 5, 6]
        with patch('runtime_mlx.inkling.generate._prefill', return_value=(None, Mock(), None, 0)):
            def run(frame, drafter):
                cache.fingerprints = (((800, 400), frame),)
                return cache.prefill(model, ids, ordered=False, drafter=drafter)[-1]

            self.assertEqual(run(b'left', draft), 0)
            self.assertEqual(run(b'right', draft), 0)
            self.assertEqual(run(b'right', draft), 6)
            self.assertEqual(run(b'right', Mock()), 0)

    def test_changed_and_appended_images(self):
        cache = ImageCache(max_entries=1, min_tokens=1)
        first = ((800, 400), b'left')
        second = ((800, 400), b'right')
        tokens = [1, IMAGE, 2]
        cache.fingerprints = (first,)
        cache._store(tokens, Mock(), None)
        cache.fingerprints = (second,)
        self.assertIsNone(cache._match(tokens + [3], False))
        cache.fingerprints = (first, second)
        self.assertIsNotNone(cache._match(tokens + [3, IMAGE, 2], False))
        self.assertIsNone(cache._match([4, IMAGE, 2, 3], False))

    def test_reencode_on_drafter_change(self):
        # Vision runs before prefill can invalidate an old model/drafter snapshot.
        from PIL import Image
        engine = object.__new__(Inkling)
        engine.tower, engine.m, engine.drafter = Mock(), Mock(), Mock()
        cache = engine.prompt_cache = ImageCache(max_entries=1, min_tokens=1)
        cache._owner = (engine.m, engine.drafter)
        job = {'ids': [1, IMAGE, 2, 3], 'images': [Image.new('RGB', (40, 40))], 'use_cache': True}
        with patch('inkling_server.encode', return_value=mx.zeros((1, 1))) as encode, \
                patch.object(server.Engine, '_run'):
            engine._run(job, None, None)
            cache._store(job['ids'][:-1], Mock(), engine.drafter)
            engine._run(job, None, None)
            self.assertEqual(encode.call_count, 1)
            engine.drafter = Mock()
            engine._run(job, None, None)
            self.assertEqual(encode.call_count, 2)

    def test_two_screenshots_across_prefill_boundary(self):
        # Stand in for the vision tower with identifiable features, one per patch.
        engine = object.__new__(Inkling)
        engine.tower = Mock()
        embed = Mock(side_effect=lambda ids: ids[..., None].astype(mx.float32))
        engine.m = SimpleNamespace(embed=embed)
        screens = [mx.array([[10.], [11.]]), mx.array([[20.], [21.]])]
        job = {'images': screens, 'use_cache': False}

        def prefill(engine, job, emit, gone):
            first = engine.m.embed(mx.array([[1, IMAGE, IMAGE, 2, IMAGE]]))
            second = engine.m.embed(mx.array([[IMAGE, 3]]))
            self.assertEqual(first.flatten().tolist(), [1, 10, 11, 2, 20])
            self.assertEqual(second.flatten().tolist(), [21, 3])
            self.assertIs(engine.m.embed, embed)

        with patch('inkling_server.encode', side_effect=lambda tower, im: im), \
                patch.object(server.Engine, '_run', prefill):
            engine._run(job, None, None)
        self.assertIs(engine.m.embed, embed)


class LabelGrounding(unittest.TestCase):
    def test_require_single_explicit_click(self):
        text = {'type': 'text', 'text': 'Click "Export PDF"'}
        user = {'role': 'user', 'content': [text, {'type': 'image_url'}]}
        req = {'grounding': 'labels', 'messages': [user], 'tools': [CLICK]}
        self.assertEqual(requested_label(req), 'Export PDF')
        for override in [dict(grounding=None), dict(tool_choice='none'),
                         dict(messages=[{'role': 'system', 'content': 'Only inspect'}, user]),
                         dict(tools=[dict(CLICK, function=dict(CLICK['function'], description='Pixels'))])]:
            self.assertIsNone(requested_label(req | override))
        text['text'] += ' if the file exists'
        self.assertIsNone(requested_label(req))

    def test_skip_partial_duplicate_and_low_confidence_matches(self):
        match = {'text': 'New Tab', 'confidence': .5, 'box': [.1, .2, .4, .6]}
        self.assertEqual(center([match], 'new tab'), {'x': 250, 'y': 400})
        self.assertIsNone(center([match], 'New'))
        weak = dict(match, confidence=.1)
        self.assertIsNone(center([match, weak], 'New Tab'))
        self.assertIsNone(center([weak], 'New Tab'))

    def test_reconcile_ocr_scales(self):
        native = {'text': 'Print', 'confidence': .9, 'box': [.1, .2, .2, .3]}
        enlarged = dict(native, box=[.11, .19, .19, .31])
        other = dict(native, box=[.5, .2, .6, .3])
        expected = {'x': 150, 'y': 250}
        self.assertEqual(center([], 'Print', [enlarged]), expected)
        self.assertEqual(center([native], 'Print', [enlarged]), expected)
        self.assertIsNone(center([native], 'Print', [other]))
        self.assertIsNone(center([native, other], 'Print', [enlarged]))
        self.assertIsNone(center([native], 'Print', [enlarged, other]))


class AuditHardeningTests(unittest.TestCase):
    def test_encode_padding_normalizes_to_exact_minus_one(self):
        captured = {}

        def fake_tower(patches, image_grid_thw=None):
            captured['patches'] = np.array(patches)
            return mx.zeros((patches.shape[0], 4))

        im = Image.new('RGB', (45, 45), (255, 255, 255))
        encode(fake_tower, im)
        arr = captured['patches']
        # Patch (1, 1) covers pixels [40..80, 40..80]; pixel (5, 5) inside patch (1,1) is padded border.
        pad_val = float(arr[3, 10, 10, 0])
        self.assertAlmostEqual(pad_val, -1.0, places=6)
        self.assertAlmostEqual(float(arr[0, 0, 0, 0]), 1.0, places=6)

    def test_protocol_adapters_and_multitool_required(self):
        tool2 = {'type': 'function', 'function': {'name': 'type_text', 'parameters': {'type': 'object'}}}
        tools, names = inkling_server.request_tools({'tools': [CLICK, tool2], 'tool_choice': 'required'})
        self.assertEqual(names, {'click', 'type_text'})
        self.assertEqual(len(tools), 2)

        img = {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AAAA'}}
        oai_a = inkling_server.anthropic_to_openai({
            'messages': [
                {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}, img]},
                {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'click', 'input': {'x': 1, 'y': 2}}]},
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1', 'content': [img]}]},
            ],
            'tools': [{'name': 'click', 'input_schema': {'type': 'object'}}],
            'tool_choice': {'type': 'any'},
        })
        self.assertEqual(oai_a['tool_choice'], 'required')
        self.assertEqual(oai_a['messages'][2]['content'][0], img)

        url = 'data:image/png;base64,AAAA'
        oai_r = inkling_server.responses_to_openai({
            'input': [
                {'role': 'user', 'content': [{'type': 'input_text', 'text': 'see'}, {'type': 'input_image', 'image_url': url}]},
                {'type': 'function_call', 'call_id': 'c1', 'name': 'click', 'arguments': '{"x":1,"y":2}'},
                {'type': 'function_call_output', 'call_id': 'c1', 'output': [{'type': 'input_image', 'image_url': url}]},
            ],
        })
        self.assertEqual(oai_r['messages'][0]['content'][1]['image_url'], url)
        self.assertEqual(oai_r['messages'][2]['content'][0]['image_url'], url)

    def test_gpu_queue_bails_when_client_gone(self):
        eng = object.__new__(Inkling)
        eng._gpu_lock = threading.Lock()
        eng._gpu_lock.acquire()
        try:
            with self.assertRaises(server.ClientGone):
                eng._run({}, lambda *a: None, lambda: True)
        finally:
            eng._gpu_lock.release()

    def test_m4_verify_curve_monotonic(self):
        short = m4_verify_ms_for_ctx(64, max_T=8)
        long_ = m4_verify_ms_for_ctx(4096, max_T=8)
        self.assertEqual(len(short), 8)
        self.assertTrue(all(short[t] < short[t + 1] for t in range(1, 8)))
        self.assertTrue(all(long_[t] > short[t] for t in range(1, 9)))

    def test_opening_prefix_only_and_missing_snapshot(self):
        tensors = {'t': mx.zeros((1,))}
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                inkling_server.prompt_cache_disk, '_serialize_mlx_snapshot', return_value=(tensors, {})):
            directory = Path(tmp) / 'private'
            cache = ImageCache(cache_dir=directory, prefix_only=True)
            self.assertEqual(directory.stat().st_mode & 0o077, 0)
            cache._model_key = 'test'
            ids = [1] * cache.prefix_size
            cache._save_disk('prefix', ids, Mock(), None, (), False)
            cache.allow_prefix_write = True
            cache._save_disk('rolling', ids, Mock(), None, (), False)
            cache._save_disk('prefix', ids + [2], Mock(), None, (), False)
            self.assertFalse(cache._disk_index)
            cache._save_disk('prefix', ids, Mock(), None, (), False)
            self.assertEqual(len(cache._disk_index), 1)
            fresh = ImageCache(cache_dir=directory, prefix_only=True)
            fresh._model_key = 'test'
            self.assertIsNotNone(fresh._match(ids + [3], False))
            next(directory.glob('*.safetensors')).unlink()
            with patch.object(fresh, '_materialize_disk_entry', side_effect=FileNotFoundError):
                self.assertIsNone(fresh.lookup(Mock(), ids + [3], False))
            self.assertFalse(fresh._disk_index)

    def test_optane_disk_cache_persistence_and_eviction(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_tensors = {'kv_f16.0': mx.zeros((2, 8, 4, 128), dtype=mx.float16)}
            fake_fields = {'fast': True, 'n_slots': 1, 'seq_len': 4, 'kv_len': [4], 'kv_start': [0],
                           'kv_cap': [256], 'kv_is_sliding': [False]}
            with patch.object(inkling_server.prompt_cache_disk, '_serialize_mlx_snapshot',
                              return_value=(fake_tensors, fake_fields)):
                c1 = ImageCache(max_entries=1, min_tokens=4, cache_dir=tmp, max_disk_entries=2)
                c1._model_key = 'testkey'
                fp1 = ((800, 400), b'\x01' * 32)
                c1._save_disk('prefix', [1, 2, 3, 4], Mock(), None, (), True)
                c1._save_disk('rolling', [1, 2, 3, 4, IMAGE, 5], Mock(), None, (fp1,), True)
                # Reload fresh ImageCache (simulating server restart) and verify disk hit + image check!
                c2 = ImageCache(max_entries=1, min_tokens=4, cache_dir=tmp, max_disk_entries=2)
                c2._model_key = 'testkey'
                c2.fingerprints = (fp1,)
                hit = c2._match([1, 2, 3, 4, IMAGE, 5, 6], True)
                self.assertIsNotNone(hit)
                self.assertEqual(len(hit['tokens']), 6)
                # Different screenshot must fall back to the 4-token text prefix!
                c2.fingerprints = (((800, 400), b'\x02' * 32),)
                hit2 = c2._match([1, 2, 3, 4, IMAGE, 5, 6], True)
                self.assertIsNotNone(hit2)
                self.assertEqual(len(hit2['tokens']), 4)
                # Eviction keeps 'prefix' over older 'rolling' when cap=2 is exceeded.
                c2._save_disk('rolling', [9, 9, 9, 9], Mock(), None, (), True)
                self.assertEqual(len(c2._disk_index), 2)
                self.assertEqual(len(list(Path(tmp).glob('ink_*.safetensors'))), 2)
