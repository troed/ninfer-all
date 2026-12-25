# NInfer-all fork

This is troed's fork of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). It is a
C++/CUDA inference engine, but this fork is focused on Mistral 5 Nano and the changes we have made
here. It is not a mirror of upstream's README.

[Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/) ·
[Mistral 5 Nano guide](docs/mistral5.md) · [Full changelog](CHANGELOG)

## Testing scope

The quick start below is the only preset we use ourselves, and the only preset we claim to have run
and tested ourselves: Mistral 5 Nano on three NVIDIA RTX A2000 12 GB cards (`sm_86`), with
host-resident experts. The other configurations in the measurements are historical experiments, not
additional supported presets. Other models, GPUs, APIs, and options in upstream's documentation are
references, not verified claims for this fork.

The quick start records the preset used with binary `1c8961410`. This README change is
documentation-only and does not add a new GPU test run.

## Fork differences and developments

### Mistral 5 Nano

- **Host-expert placement.** The fork adds profile-ordered pinned host placement and exclusive
  VRAM↔host slots with `--expert-fxs`. The measured exclusive-slot setup reduces duplicate expert
  storage and avoids steady artifact-file reads.
- **Prompt and expert exchange overlap.** Peer expert delivery and asynchronous reply receipt can
  overlap transfers with computation instead of serializing them on the compute stream. Matched
  checks produced byte-identical outputs.
- **Disabled-thinking template.** The Mistral 5 chat template closes an empty thinking block when
  thinking is disabled instead of producing malformed output.
- **Dense tensor parallelism (experimental).** The fork also contains dense tensor-parallel work for
  Mistral 5 Nano. The quick start's `--tensor-parallel` also selects this path in the current source.
  A recorded three-card experiment had a prefill regression and a parity failure, so we do not present
  it as a validated production configuration.
- **Selected upstream changes.** The fork integrates selected upstream fixes and performance changes
  as they are reviewed and ported. Upstream's current documentation may describe changes that are not
  present in this fork.

### Measurements on our hardware

These are reference measurements, not promises for other hardware. Both comparisons used fresh
prompts, greedy `temperature=0`, MTP off, and the median of three runs on three RTX A2000 12 GB cards
with 62 GiB of RAM.

The host-slot comparison used matched test presets (`expert-host-mib=31000`, `expert-lock=true`
versus `expert-fxs=true`):

| Measurement | Pinned host (`--expert-lock`) | Exclusive slots (`--expert-fxs`) |
|---|---:|---:|
| Short-prompt decode (tok/s) | 55.35 | 54.57 |
| Prompt prefill, ~2,866 tokens (tok/s) | 1,420.68 | 1,466.15 |
| Three-request aggregate (tok/s) | 73.63 | 78.05 |
| Three-request per-request (tok/s) | 36.19 | 35.13 |
| Three-request wall time (s) | 5.22 | 4.92 |
| Process RSS after model load (GiB) | 43.50 | 41.90 |
| Artifact reads during 128-token decode | 2,098,987,008 B, 5,079 calls | 0 B, 0 calls |

Short-prompt decode ranges overlapped, and startup was not a controlled comparison.

The asynchronous reply receipt comparison used the production host-expert preset with `cache_n = 0`
and matched prompt tokens; the production binary was `20aeced0` against this branch:

| Prompt length | Production (tok/s) | Async reply receipt (tok/s) |
|---|---:|---:|
| ~2,866 tokens | 1,487.00 | 1,554.25 |
| ~7,573 tokens | 1,681.22 | 1,816.09 |
| ~15,760 tokens | 1,650.76 | 1,774.75 |
| ~31,466 tokens | 1,618.80 | 1,747.85 |

A short 200-character prompt was inconclusive (+0.44% paired median); concurrent-decode ranges varied
by about 2% with the decode path unchanged.

## Quick start: our Mistral 5 Nano preset

This is the single-model preset we use. It does not start a router or serve any other model.

```bash
MODEL="$HOME/ninfer-models/nemochonk/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP-overlay.ninfer"
ninfer-serve "$MODEL" \
  --model-id Mistral-5-Nano \
  --devices 0,1,2 \
  --tensor-parallel \
  --expert-residency host \
  --expert-host-mib 48000 \
  --expert-locked-mib 0 \
  --expert-dma-share 1 \
  --max-context 262144 \
  --max-concurrency 3 \
  --spec none \
  --kv-dtype rk4v4-e8 \
  --prefill-chunk 2048 \
  --vision \
  --vision-residency overlay
```

After the server reports readiness, send a chat request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Mistral-5-Nano","messages":[{"role":"user","content":"Hello"}]}'
```

## Documentation and license

- [Mistral 5 Nano guide](docs/mistral5.md)
- [Upstream documentation](https://iamwavecut.github.io/ninfer-all/docs/)
- [Full changelog](CHANGELOG)
- [Contributors](CONTRIBUTORS.md)

The engine is Apache-2.0; model artifacts retain their own licenses.
