"""Exercise Inkling's actual tokenizer and tool grammar without loading weights."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
from tokenizers import Tokenizer
from labels import CLICK, center, requested_label
from inkling_server import IMAGE, MODELS, ImageCache, Inkling, OutputParser, decode, server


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
