# metronome

Reproducible inference benchmarks for agent-shaped traffic, focused on tail
inter-token latency rather than peak throughput.

Decode is supposed to tick at a steady rate. This measures what breaks the beat.

## Why this exists

Most inference benchmarks pick one input length and one output length and sweep
concurrency. Real agent traffic does not look like that. It looks like a mixture
of very different request shapes arriving at the same time, and the interference
*between* those shapes is usually the thing users actually feel.

A 100,000-token repository scan and a 500-token tool call sharing a GPU is not an
edge case. It is Tuesday. And when it happens, the number that moves is not
throughput, it is the gap between consecutive tokens in somebody else's stream.

metronome generates seeded, agent-shaped traces, replays them at controlled
request rates, and analyzes the result with tail latency as the primary outcome.

## The two ideas worth stealing

**1. Seeded traces, verified byte-for-byte.**

Every trace is generated from a fixed seed, so comparing two serving topologies
means comparing them on *the same requests in the same order*, down to the
placement of the rare giant prompts that drive the tail. Hash the trace files and
confirm it rather than trusting it:

```bash
sha256sum runs/topology-a/rps-1p2/mixed.jsonl runs/topology-b/rps-1p2/mixed.jsonl
```

If those hashes match, a difference between the two runs is a real difference,
not a lucky draw. This is the cheapest thing you can do to make an inference
benchmark trustworthy, and it is routinely skipped.

**2. Event-window tail latency, not whole-run.**

P99 inter-token latency averaged over an entire run is close to meaningless,
because thousands of healthy 45 ms gaps dilute the stalls you care about. The
analyzer computes P99 ITL *within the windows where long prefills are actually in
flight*.

On one measured run the whole-run figure was 73.6 ms while the event-window
figure for the same data was 1,842 ms. A 25x difference, and only one of them
describes what a user experienced.

## The workload

Five request shapes, mixed by probability, each carrying a deterministic shared
prefix of a realistic size (agents resend the same system prompt and repository
context constantly, which is what makes prefix caching worth anything):

| shape | share | input tokens | output tokens | shared prefix |
|---|---|---|---|---|
| tool call | 30% | 512 to 4,096 | 32 to 128 | 1,024 |
| code edit | 28% | 4,096 to 12,288 | 256 to 1,024 | 2,048 |
| code generation | 19% | 2,048 to 8,192 | 1,024 to 4,096 | 1,024 |
| repository analysis | 18% | 12,288 to 24,576 | 256 to 2,048 | 8,192 |
| whole repository scan | 5% | 98,304 to 116,736 | 256 to 2,048 | 49,152 |

The shapes and probabilities live in `WORKLOADS` in `metronome/generate_trace.py`
and are meant to be edited for your own traffic. `validate_workloads()` will
refuse to generate if the probabilities do not sum to 1.0 or if a shape would
overflow the context window after prompt expansion.

## Install

No dependencies. Python 3.9+ standard library only.

```bash
git clone https://github.com/<you>/metronome.git
cd metronome
```

## Usage

Generate a scouting ladder of timed traces:

```bash
python3 -m metronome.scout \
  --output-dir runs/my-topology \
  --rates 0.3,0.6,0.8,1.0,1.2,1.5,2.0,3.0 \
  --duration-seconds 60 \
  --seed 20260813
```

This writes `warmup.jsonl`, a `scout.json` manifest, and one `rps-<rate>/mixed.jsonl`
per rate. Run the warm-up once per deployment before measuring, so prefix caches
are populated and you are not measuring a cold start.

Replay each phase against your endpoint with whatever client you prefer, then
analyze:

```bash
python3 -m metronome.analyze_interference \
  --trace runs/my-topology/rps-1p2/mixed.jsonl \
  --result runs/my-topology/rps-1p2/result.json \
  --slo-ttft-seconds 5.0 \
  --slo-itl-p99-seconds 0.1 \
  --output runs/my-topology/rps-1p2/interference.json
```

`--result` is the client's own output. The analyzer expects the field names that
`vllm bench serve` produces (`ttfts`, `itls`, `input_lens`, `output_lens`,
`start_times`, `duration`), so if you use a different client you will need to map
onto that shape.

The analyzer reports SLO attainment and goodput (a request is compliant only if
TTFT *and* its own P99 ITL both pass), per-shape end-to-end latency, per-session
spread, event-window tail ITL, and how many long prefills landed in the phase.

## Trace format

`trace.jsonl`, one request per line:

```json
{
  "request_id": "mixed-0042",
  "workload": "repository_analysis",
  "session_id": "sess-07",
  "start_after_seconds": 12.480,
  "prompt": "...",
  "input_tokens_nominal": 18432,
  "output_tokens": 1024
}
```

`start_after_seconds` is the offset from the start of the phase, so a replay
client just sleeps until each request is due. Output length is meant to be forced
(`--ignore-eos` in vLLM) so that total token counts are identical across runs and
throughput differences reflect the system rather than the model's stopping
behavior.

## What is not here

The Kubernetes orchestration. The runs behind this were driven on GKE with
role-aware metric collection, DCGM sampling, and per-pod vLLM scraping, and all
of that is specific enough to one cluster that publishing it would be
misleading rather than useful. What is here is the part that determines whether
your numbers mean anything: trace generation, the seed discipline, and the
analysis.

## Calibration notes

`PROMPT_EXPANSION_FACTOR` (default 1.10) converts nominal token counts into
generated text length. It was measured at 1.0662 to 1.0698 across 2,304 to 98,303
nominal tokens with the Qwen3.x tokenizer. **Re-measure it if you change model
family**, or your "100K token" prompts will not be 100K tokens.

`MAX_MODEL_LEN` (default 131,072) must match what you serve.

## License

MIT
