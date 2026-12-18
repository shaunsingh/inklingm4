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
- BF16 vision via [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) 0.8.5. Setup extracts selected modules and license from a checksum-verified wheel. This integration uses private LookAtMyQuant APIs. Retest screenshot and tool-result paths after upgrades.
- 32,768 tokens including images and output, 4,096 default output tokens, temperature 0, FP8 global KV and 1,024-token prefill chunks. Metal resident limit: the lower of 6.4 GB and the system recommendation. This is not a total memory cap.
- The server keeps a 3,840-token text checkpoint plus the most recent prompt snapshot in RAM. Reuse requires matching token IDs, model and drafter. For image reuse the previous pixels and dimensions must also match. Check `usage.prompt_tokens_details.cached_tokens`. Set `cache_prompt: false` to bypass prompt reuse. OCR has a separate one-frame cache.

## Verification

```sh
.venv/bin/python -m unittest test_frames  # needs the downloaded tokenizer
.venv/bin/python bench_labels.py          # OCR only
# With the server running:
.venv/bin/python bench_inkling.py auto --effort low --limit 768
.venv/bin/python bench_inkling.py labels --both --toolbar --limit 768
.venv/bin/python bench_inkling.py labels --inbox --limit 768
.venv/bin/python bench_prefix.py          # replaces the warm text checkpoint
```

### Measurements on the 16 GB M4 Air

| Synthetic probe | Time | Reused prompt tokens |
| --- | ---: | ---: |
| Droid text, first launch | 57.2 s | 0 on first call |
| Droid text, repeated after an image session | 21.1 s | 3,840 on first call |
| 5,561-token screenshot request, cache bypassed | 56.8 s | 0 |
| Same text with changed pixels | 21.8 s | 3,840 |
| Identical image retry | 4.4 s | 5,560 |

The two text sessions each generated 132 tokens. Initial prefill fell from 44.7 to 8.6 seconds. On the mirrored dialogs, changing the pixels changed the answer from `Discard` to `Save`. MLX reported 6.02 GB active after vision load and 9.96 GB peak during these probes.

Native OCR found 28/40 synthetic targets and adaptive OCR found 40/40. In a separate endpoint run, 11/11 label proposals landed inside the targets at a median 46 ms including repeated frames. The `+` icon required model inference and took 32.1 seconds. These are individual synthetic measurements, not general accuracy or latency estimates.
