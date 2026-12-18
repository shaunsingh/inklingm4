# Inkling on an M4 MacBook Air

Run Inkling 2 Mini locally on Apple Silicon. Send text or screenshots to an OpenAI-compatible Chat Completions endpoint and receive text or tool proposals. The server listens on `127.0.0.1:8080` and never executes clicks.

Tested on an M4 Air with 16 GB of unified memory and an external Intel Optane P1600X. An external drive is optional.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and the Xcode Command Line Tools. Allow about 6 GB for model files plus space for the Python environment.

```sh
git clone https://github.com/shaunsingh/inklingm4.git
cd inklingm4
./setup.sh
# Optional: export INKLING_MODELS="/Volumes/MyDrive/models"
./fetch.sh
./run.sh
```

By default, use `models/` in the checkout. For external storage, mount the drive and export the same absolute `INKLING_MODELS` path in each shell used for downloads, startup or tests. Run `./fetch.sh` again to verify existing files against the pinned checksums.

From a second terminal:

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 6 times 7?"}]}'
```

Send one request at a time. For SSE, set `stream: true` and `stream_options.include_usage: true`. For images, include a base64 PNG, JPEG or WebP data URL in `image_url.url` in a user or tool content array. Limits: 24 MiB per request, eight images, 20 megapixels each. The longest edge is scaled to at most 1,600 pixels.

## Propose a point

Run this example from the checkout. Coordinates range from 0 to 1,000 on each axis, origin top left.

```sh
.venv/bin/python - <<'PY'
from bench_inkling import propose
seconds, finish, point, usage = propose('toolbar.png', 'Click "Export PDF"', 'labels', 768)
print(seconds, finish, point, usage)
PY
```

![Synthetic toolbar with Export PDF at the top right](toolbar.png)

Use `auto` instead of `labels` for model-only inference. For literal text, opt into `grounding: "labels"` with the exact `labels.CLICK` schema, one user image and a command such as `Click "Export PDF"`. The Swift helper runs Apple Vision locally. For small text it also checks a contrast-enhanced 2× image. Ambiguous results or a missing helper fall back to Inkling. Check `usage.grounding` for `apple-vision`. Validate proposed arguments and bounds in your client.

## Optional: Factory Droid

With Droid and `jq` installed, try a read-only session in a dedicated directory:

```sh
mkdir -p probe
cp target-right.png probe/sample.png
printf 'orchid-5742\n' > probe/value.txt
./droid-inkling --cwd "$PWD/probe" 'Use Read once on value.txt. Reply only with its contents.'
./droid-inkling --cwd "$PWD/probe" 'Use Read once on sample.png. Which button label is on the right? Reply only with the label.'
```

Expected: `orchid-5742`, then `Save`. For the mirrored case, copy `target-left.png` to `probe/sample.png` and ask the same question. Expect `Discard`.

Use trusted inputs. Droid performs the file reads. The wrapper enables only `Read`, disables built-in skills, cloud sync and telemetry, and selects Inkling for main, spec and compaction through a separate `droid.json`. Model inference is local. Droid 1.33 reported `factory_credits` on this route, so check account usage separately. The default reasoning effort is `low`. Try `INKLING_EFFORT=none ./droid-inkling ...` for simple lookups.

## Runtime and cache

- [LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) 0.8.7 with the [5.4 GB quant](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB), [4-bit DSpark v2 drafter](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter) and [OpenUncensored LoRA](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA). Check startup output for 20/20 attention projections. That count verifies attachment, not behavior. Consult upstream licenses for each component.
- BF16 vision via [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) 0.8.5 (with zero-padding before `/127.5 - 1.0` so padded borders normalize to exact `-1.0`). Setup extracts selected modules and license from a checksum-verified wheel. This integration uses private LookAtMyQuant APIs. Retest screenshot and tool-result paths after upgrades.
- 32,768 tokens including images and output, 4,096 default output tokens, temperature 0, `--codec latin` (118,496 active tokens keeping all special tokens, `-55 MB` RAM), **FP16 global KV** (4 global layers, ~16 KB/token; 30× lower split-prefill cache-resume logit drift than `fp8`), and 1,024-token prefill chunks. The idle Metal wired limit is the lower of 7.2 GB and the system recommendation so resident weights (`5.96 GB` active) do not page out while idle.
- **M4 8-core acceleration:** On Apple M4 (`applegpu_g16`), calibrates EAGLE-2's Bayes subtree selector to measured 8-core M4 latency (`max_T=8`, `draft_ms=10.0 ms`, replacing M5 MPP constants) and sets `DenseStage.dequant_f16` `ntg=24` (`3 × 8` cores). Boosts greedy decode by **+13.5% median** (`8.90 -> 10.10 tok/s`) and **+38.0% prose** (`7.32 -> 10.10 tok/s`) with exact lossless output. Disable with `INKLING_M4_ACCEL=0`.
- **Protocol & concurrency:** Serves `/v1/chat/completions`, `/v1/responses` (preserving `input_image`), and `/v1/messages` (`tool_choice: auto|none|any|tool` and `tool_result` images), with FIFO GPU queueing (`--max-queue 4`). `tool_choice: "required"` / `{"type": "any"}` preserves Inkling's thinking channel rather than prefilling raw JSON headers.
- **Optional persistent disk prefix cache (`--prompt-cache-dir`):** Persists image-fingerprinted `.safetensors` checkpoints (`prefix`, `frame`, `rolling`, up to 8 slots) across restarts at 0 MB idle RAM, automatically upgrading shorter text hits (3,840 tok) to longer pre-image boundaries (up to 6,144 tok). Without `--prompt-cache-dir`, falls back to in-memory checkpoints.
- Reuse requires matching token IDs, model, KV mode, codec, and drafter. For image reuse the previous pixels and dimensions must also match. Check `usage.prompt_tokens_details.cached_tokens`. Set `cache_prompt: false` to bypass prompt reuse. OCR has a separate one-frame cache.
- Greedy decoding: M4-calibrated EAGLE-2 (`max_T=8`). To experiment with linear DSpark verification and up to eight copy tokens, run `INKLING_DRAFT_WIDTH=4 ./run.sh`. Valid widths: `0` (EAGLE-2), `3`, `4`, `5`, `6`. Positive temperatures use the upstream sampler.

## Verification

```sh
.venv/bin/python -m unittest test_frames  # needs the downloaded tokenizer
.venv/bin/python bench_labels.py          # OCR only
# Stop the server before this offline comparison to fit one model in memory:
.venv/bin/python bench_decode.py --widths 4 0 --dialogs --cache-mib 256
# With the server running:
.venv/bin/python bench_inkling.py auto --effort low --limit 768
.venv/bin/python bench_inkling.py auto --effort none --toolbar --limit 384
.venv/bin/python bench_inkling.py auto --effort none --both --brief --limit 384
.venv/bin/python bench_inkling.py labels --both --toolbar --limit 768
.venv/bin/python bench_inkling.py labels --inbox --limit 768
.venv/bin/python bench_prefix.py          # replaces the warm text checkpoint
.venv/bin/python bench_prefix.py --frame  # different questions on the same frame
```

### Measurements on the 16 GB M4 Air

#### Decode throughput

With the 8-core GPU on AC power, I warmed each width and rotated the starting width across three text prompts, then reversed the order between the two dialogs. These are decode tokens/s from LookAtMyQuant, excluding prefill, with prompt reuse off. The text limit was 128 tokens including reasoning. Code and prose reached the limit. Each cell represents one generation.

| 256 MiB allocation cache | Stock EAGLE-2 | Linear 4 |
| --- | ---: | ---: |
| Planets | 11.70 | 10.48 |
| Binary search | 11.77 | 10.15 |
| Prose | 8.70 | 8.19 |
| Save on left | 10.88 | 10.39 |
| Save on right | 11.61 | 11.17 |

Both strategies proposed points inside both targets. The token hashes matched for code and both dialogs, but differed for planets and prose. In an earlier sweep with `--cache-mib 1024 --widths 0 3 4 5`, text medians were 9.09, 9.10, 10.03 and 9.18 tokens/s respectively. Run order and load varied, so these runs don't isolate the effect of the allocation cache. Use `--repeats 3` for multiple text sweeps. Compare wall times and token counts as well as decode rates.

#### End-to-end latency

| Synthetic probe | Time | Reused prompt tokens |
| --- | ---: | ---: |
| Droid text, first launch | 57.2 s | 0 on first call |
| Droid text, repeated after an image session | 21.1 s | 3,840 on first call |
| Changed screenshot, previous fixed checkpoint | 27.18 s | 3,840 |
| Changed screenshot, new pre-image checkpoint | 8.87 s | 5,341 |
| Identical image retry, new profile | 5.24 s | 5,560 |
| Cache bypassed, new profile | 70.21 s | 0 |

In `bench_prefix.py`, the 5,561-token prompt starts with a long catalog. Swapping the screenshot changed the answer from `Discard` to `Save`. With the new checkpoint, prefill on the changed frame fell from 21.6 to 3.5 seconds. Both runs generated 61 tokens for `Save`. The first frame took 75.52 and 72.17 seconds respectively. MLX reported 6.02 GB active after vision load and a peak of 10.03 GB in the new run. This gain depends on a shared text prefix before the image.

The two earlier Droid text sessions each generated 132 tokens. Initial prefill fell from 44.7 to 8.6 seconds.

Native OCR found 28/40 synthetic targets and adaptive OCR found 40/40. In a separate endpoint run, 11/11 label proposals landed inside the targets at a median 46 ms including repeated frames. The `+` icon required model inference and took 32.1 seconds. These are individual synthetic measurements, not general accuracy or latency estimates.

#### Different questions on one screenshot

On battery, I compared two runs of `bench_inkling.py auto --effort none --toolbar --limit 384` without OCR. Both hit all six targets, including the two mirrored Save buttons. The first toolbar question was `Export PDF`. Each subsequent question reused 574 tokens with the frame checkpoint.

| Toolbar follow-up | Before | With frame checkpoint | Completion tokens, before / after |
| --- | ---: | ---: | ---: |
| New Tab | 15.65 s | 8.46 s | 100 / 100 |
| Preview | 19.28 s | 28.97 s | 122 / 286 |
| + | 29.73 s | 19.64 s | 191 / 191 |

Total prefill for the three follow-ups fell from 20.6 to 1.3 seconds. The model generated more tokens for Preview. The three follow-ups took 64.67 vs 57.06 seconds combined, while the full six-request run including new frames took 134.55 vs 147.86 seconds. Generation speed varied between runs.

To isolate input processing, I warmed each image and alternated the order of reuse and bypass for four new questions per image (`bench_prefix.py --frame`). Median HTTP latency with a one-token output limit:

| Fixture | Bypass | Reuse | Cached tokens |
| --- | ---: | ---: | ---: |
| Toolbar (1120 × 640) | 7.507 s | 0.514 s | 574 |
| Inbox (1280 × 800) | 10.614 s | 0.544 s | 766 |

These one-token probes measure startup latency, not completed tool calls or decoding throughput.

The frame checkpoint is restricted to single-image requests; multi-image follow-ups reuse matching text or the full rolling prompt prefix. Under `--global-kv fp8`, split-prefill resume introduced up to `0.5187` max logit drift; switching to `--global-kv fp16` cut that 30× to `0.0174`, and the two-screenshot follow-up (Save moving right -> left) now hits cleanly at both `none` (`193` tokens, `350` cached) and `low` (`162` tokens, `352` cached). With Optane disk prefix caching (`--prompt-cache-dir`), cold post-restart Factory Droid text sessions reuse `3,840` tokens (`28.64 s` vs `80.85 s` uncached).

#### Choosing a tool budget

For model-only proposals, start with `auto` and allow room for reasoning. With `--both --brief --effort none --limit 384`, three of four short requests produced correct proposals. On the right-hand Save layout, the request for `Discard` reached the limit without returning a point. Forcing the function with `named` produced a point in 28 tokens on each Save dialog, but one was `(0, 0)` and missed. Check the finish reason and coordinates before using a proposal.
