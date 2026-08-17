#!/usr/bin/env python3
"""Generate deterministic vLLM timed traces for P/D latency-isolation tests."""

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


CHUNK_SIZE = 16
MAX_MODEL_LEN = 131072

# The upstream timed-trace loader decodes synthetic token IDs and the server
# tokenizes the resulting text again, so the prompt the server actually sees is
# longer than the nominal length generated here.
#
# Measured for Qwen/Qwen3.8-27B on 2026-08-16 against a five-point probe
# spanning 2,304 to 98,303 nominal tokens
# (artifacts/qwen38-qualification-r01/): the observed ratio was 1.0662-1.0698
# and did not drift with length. The value below carries a margin over the
# measured maximum. Re-measure when the served model or tokenizer changes;
# server-reported input_lens remain authoritative.
PROMPT_EXPANSION_FACTOR = 1.10


@dataclass(frozen=True)
class TraceConfig:
    duration_seconds: int = 180
    interactive_rps: float = 0.8
    seed: int = 20260813
    session_count: int = 32
    burst_times: Tuple[float, ...] = (45.0, 90.0, 135.0)
    burst_size: int = 8
    max_output_length: Optional[int] = None
    request_count: Optional[int] = None
    interference_input_range: Tuple[int, int] = (20000, 26000)


# name, probability, input range, output range, shared session/repository
# prefix in tokens. Probabilities must sum to 1.0: _weighted_workload falls
# through to the last entry, so a short sum silently inflates whichever shape
# is listed last.
#
# The prefix column matters as much as the lengths. A coding agent re-sends the
# same repository and conversation context every turn, and how much of a prompt
# is reusable is what prefix-cache-aware routing decides on. A single global
# prefix would make a 96K repository scan look as cache-cold as a 512-token
# tool call, which is not how either behaves.
WORKLOADS = (
    ("tool_call", 0.30, (512, 4096), (32, 128), 1024),
    ("code_edit", 0.28, (4096, 12288), (256, 1024), 2048),
    ("code_generation", 0.19, (2048, 8192), (1024, 4096), 1024),
    ("repository_analysis", 0.18, (12288, 24576), (256, 2048), 8192),
    # Sized from the measured 1.07 expansion so the served prompt is a genuine
    # 128K-class scan (about 105K-125K real tokens) rather than a nominal one.
    ("whole_repo_scan", 0.05, (98304, 116736), (256, 2048), 49152),
)

# Long-prefill injections keep a modest shared prefix: they model cold
# repository ingestion, which is the interference the study is measuring.
INTERFERENCE_PREFIX_TOKENS = 1024


def validate_workloads() -> None:
    """Fail loudly at generation time rather than mid-benchmark.

    Two mistakes are easy to make here and both are expensive: probabilities
    that do not sum to one, and an input range that overflows the server
    context once re-tokenization expands it. The second only shows up as failed
    requests part-way through a paid run.
    """
    total = sum(workload[1] for workload in WORKLOADS)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            "workload probabilities must sum to 1.0, got {:.6f}".format(total)
        )
    for name, _, (_, max_input), (_, max_output), prefix in WORKLOADS:
        expanded = int(math.ceil(max_input * PROMPT_EXPANSION_FACTOR))
        if expanded + max_output > MAX_MODEL_LEN:
            raise ValueError(
                "workload {!r} can reach {} prompt tokens after {}x expansion "
                "plus {} output tokens, exceeding MAX_MODEL_LEN {}".format(
                    name, expanded, PROMPT_EXPANSION_FACTOR, max_output, MAX_MODEL_LEN
                )
            )
        if prefix > max_input:
            raise ValueError(
                "workload {!r} declares a {}-token shared prefix longer than its "
                "largest {}-token prompt".format(name, prefix, max_input)
            )


def _weighted_workload(rng: random.Random):
    target = rng.random()
    cumulative = 0.0
    for workload in WORKLOADS:
        cumulative += workload[1]
        if target <= cumulative:
            return workload
    return WORKLOADS[-1]


def _hashes_for_request(
    input_length: int,
    session_id: int,
    request_number: int,
    shared_prefix_tokens: int,
) -> List[int]:
    chunks = int(math.ceil(input_length / CHUNK_SIZE))
    prefix_chunks = int(math.ceil(shared_prefix_tokens / CHUNK_SIZE))
    shared_chunks = min(chunks, prefix_chunks)
    shared = [10_000_000 + session_id * 10_000 + index for index in range(shared_chunks)]
    unique = [
        100_000_000 + request_number * 10_000 + index
        for index in range(chunks - shared_chunks)
    ]
    return shared + unique


def _interactive_requests(config: TraceConfig) -> List[Dict[str, object]]:
    if config.interactive_rps <= 0:
        raise ValueError("interactive_rps must be positive")
    rng = random.Random(config.seed)
    rows = []
    timestamp = 0.0
    request_number = 0
    while True:
        if config.request_count is not None and request_number >= config.request_count:
            break
        timestamp += rng.expovariate(config.interactive_rps)
        if config.request_count is None and timestamp >= config.duration_seconds:
            break
        workload, _, input_range, output_range, prefix_tokens = _weighted_workload(rng)
        input_length = rng.randint(*input_range)
        output_length = rng.randint(*output_range)
        if config.max_output_length is not None:
            output_length = min(output_length, config.max_output_length)
        # Budget against the expanded prompt the server will actually see, not
        # the nominal length generated here.
        expanded_input = int(math.ceil(input_length * PROMPT_EXPANSION_FACTOR))
        if expanded_input + output_length > MAX_MODEL_LEN:
            output_length = max(1, MAX_MODEL_LEN - expanded_input)
        session_id = rng.randrange(config.session_count)
        rows.append(
            {
                "request_id": "interactive-{:06d}".format(request_number),
                "traffic_class": "interactive",
                "workload": workload,
                "session_id": session_id,
                "timestamp": round(timestamp, 6),
                "input_length": input_length,
                "output_length": output_length,
                "hash_ids": _hashes_for_request(
                    input_length, session_id, request_number, prefix_tokens
                ),
            }
        )
        request_number += 1
    return rows


def _interference_requests(config: TraceConfig) -> List[Dict[str, object]]:
    rng = random.Random(config.seed + 1)
    rows = []
    request_number = 0
    for burst_id, burst_time in enumerate(config.burst_times):
        if burst_time >= config.duration_seconds:
            continue
        for member in range(config.burst_size):
            # Injection size is the study's primary instrument, so it is held
            # fixed by default rather than scaled with the context window.
            # Changing it changes what the event-window ITL metric means, and
            # results either side of such a change are not comparable.
            input_length = rng.randint(*config.interference_input_range)
            output_length = rng.randint(32, min(128, MAX_MODEL_LEN - input_length))
            if config.max_output_length is not None:
                output_length = min(output_length, config.max_output_length)
            session_id = config.session_count + burst_id
            rows.append(
                {
                    "request_id": "interference-{:06d}".format(request_number),
                    "traffic_class": "interference",
                    "workload": "repository_ingest",
                    "session_id": session_id,
                    "burst_id": burst_id,
                    "timestamp": round(burst_time + member * 0.025, 6),
                    "input_length": input_length,
                    "output_length": output_length,
                    "hash_ids": _hashes_for_request(
                        input_length,
                        session_id,
                        1_000_000 + request_number,
                        INTERFERENCE_PREFIX_TOKENS,
                    ),
                }
            )
            request_number += 1
    return rows


def build_traces(config: TraceConfig):
    validate_workloads()
    interactive = _interactive_requests(config)
    interference = _interference_requests(config)
    mixed = sorted(
        interactive + interference,
        key=lambda row: (row["timestamp"], row["request_id"]),
    )
    return {"baseline": interactive, "mixed": mixed}


def write_jsonl(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=int, default=180)
    parser.add_argument("--interactive-rps", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--session-count", type=int, default=32)
    parser.add_argument("--burst-times", default="45,90,135")
    parser.add_argument("--burst-size", type=int, default=8)
    parser.add_argument("--max-output-length", type=int)
    parser.add_argument("--request-count", type=int)
    args = parser.parse_args()

    burst_times = tuple(
        float(value) for value in args.burst_times.split(",") if value.strip()
    )
    config = TraceConfig(
        duration_seconds=args.duration_seconds,
        interactive_rps=args.interactive_rps,
        seed=args.seed,
        session_count=args.session_count,
        burst_times=burst_times,
        burst_size=args.burst_size,
        max_output_length=args.max_output_length,
        request_count=args.request_count,
    )
    traces = build_traces(config)
    for name, rows in traces.items():
        write_jsonl(args.output_dir / (name + ".jsonl"), rows)

    manifest = {
        "config": {
            "duration_seconds": config.duration_seconds,
            "interactive_rps": config.interactive_rps,
            "seed": config.seed,
            "session_count": config.session_count,
            "burst_times": config.burst_times,
            "burst_size": config.burst_size,
            "max_output_length": config.max_output_length,
            "request_count": config.request_count,
            "timed_trace_chunk_hash_size": CHUNK_SIZE,
        },
        "counts": {name: len(rows) for name, rows in traces.items()},
        "workload_counts": {
            name: {
                workload: sum(1 for row in rows if row["workload"] == workload)
                for workload in sorted({row["workload"] for row in rows})
            }
            for name, rows in traces.items()
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
