#!/usr/bin/env python3
"""Build the approved, self-describing coding-agent request-rate matrix."""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence

from metronome.generate_trace import MAX_MODEL_LEN, PROMPT_EXPANSION_FACTOR
from metronome.generate_trace import TraceConfig, WORKLOADS, _hashes_for_request
from metronome.generate_trace import build_traces, write_jsonl


REQUEST_RATES = (0.1, 0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0)
TARGET_INTERACTIVE_REQUESTS = 300
MIN_MEASUREMENT_SECONDS = 60
LOW_LOAD_RATE = 0.1
LOW_LOAD_SECONDS = 600
WARMUP_REQUESTS = 64
WARMUP_REQUESTS_PER_SECOND = 8
# Warm-up caps output only; measured traces keep the full output distributions.
WARMUP_MAX_OUTPUT_TOKENS = 512
WARMUP_INGEST_PREFIX_TOKENS = 1024


def measurement_duration(request_rate: float) -> int:
    """Return the measurement duration for one baseline or mixed phase."""
    if request_rate <= 0:
        raise ValueError("request_rate must be positive")
    if math.isclose(request_rate, LOW_LOAD_RATE):
        return LOW_LOAD_SECONDS
    return max(
        MIN_MEASUREMENT_SECONDS,
        int(math.ceil(TARGET_INTERACTIVE_REQUESTS / request_rate)),
    )


def _rate_directory(request_rate: float) -> str:
    return "rps-{}".format(format(request_rate, "g").replace(".", "p"))


def build_warmup_trace() -> List[Dict[str, object]]:
    """Return a fixed warm-up pack covering all measured compute shapes.

    Output is capped only for warm-up. Measured traces retain the full intended
    output distributions. Eight repository-ingest requests exercise the long
    prefill path, while the remaining requests cycle through the four
    interactive coding-agent shapes.
    """
    # Derived from WORKLOADS rather than duplicated. A shape added to the
    # measured mix is then warmed automatically instead of first appearing cold
    # in a paid run, and there is only one place to read the mix from.
    interactive_shapes = tuple(
        (
            name,
            (min_input + max_input) // 2,
            min(WARMUP_MAX_OUTPUT_TOKENS, max_output),
            prefix,
        )
        for name, _, (min_input, max_input), (_, max_output), prefix in WORKLOADS
    )
    rows: List[Dict[str, object]] = []
    interactive_index = 0
    for request_number in range(WARMUP_REQUESTS):
        if request_number % 8 == 7:
            workload, input_length, output_length, prefix_tokens = (
                "repository_ingest",
                24000,
                128,
                WARMUP_INGEST_PREFIX_TOKENS,
            )
        else:
            workload, input_length, output_length, prefix_tokens = interactive_shapes[
                interactive_index % len(interactive_shapes)
            ]
            interactive_index += 1
        expanded_input = int(math.ceil(input_length * PROMPT_EXPANSION_FACTOR))
        if expanded_input + output_length > MAX_MODEL_LEN:
            raise ValueError("warm-up request exceeds model context")
        session_id = request_number % 32
        rows.append(
            {
                "request_id": "warmup-{:06d}".format(request_number),
                "traffic_class": "warmup",
                "workload": workload,
                "session_id": session_id,
                "timestamp": round(request_number / WARMUP_REQUESTS_PER_SECOND, 6),
                "input_length": input_length,
                "output_length": output_length,
                "hash_ids": _hashes_for_request(
                    input_length,
                    session_id,
                    2_000_000 + request_number,
                    prefix_tokens,
                ),
            }
        )
    return rows


def build_matrix(output_dir: Path) -> Dict[str, object]:
    """Write warm-up and baseline/mixed timed traces for every approved rate."""
    output_dir.mkdir(parents=True, exist_ok=True)
    warmup = build_warmup_trace()
    write_jsonl(output_dir / "warmup.jsonl", warmup)

    rate_entries: List[Dict[str, object]] = []
    for index, request_rate in enumerate(REQUEST_RATES):
        duration = measurement_duration(request_rate)
        burst_times = (duration / 3, duration * 2 / 3)
        config = TraceConfig(
            duration_seconds=duration,
            interactive_rps=request_rate,
            seed=20260813 + index,
            session_count=32,
            burst_times=burst_times,
            burst_size=2,
            max_output_length=None,
            request_count=int(request_rate * duration),
        )
        traces = build_traces(config)
        directory = _rate_directory(request_rate)
        rate_dir = output_dir / directory
        write_jsonl(rate_dir / "baseline.jsonl", traces["baseline"])
        write_jsonl(rate_dir / "mixed.jsonl", traces["mixed"])
        rate_entries.append(
            {
                "request_rate": request_rate,
                "directory": directory,
                "duration_seconds": duration,
                "burst_times": list(burst_times),
                "burst_size": config.burst_size,
                "expected_interactive_requests": request_rate * duration,
                "actual_baseline_requests": len(traces["baseline"]),
                "actual_mixed_requests": len(traces["mixed"]),
            }
        )

    manifest: Dict[str, object] = {
        "schema_version": 1,
        "rates": rate_entries,
        "trace_policy": {
            "arrival_process": "open-loop Poisson",
            "session_count": 32,
            "interference_bursts_per_phase": 2,
            "interference_requests_per_burst": 2,
            "max_output_length": None,
        },
        "duration_policy": {
            "low_load_rate": LOW_LOAD_RATE,
            "low_load_seconds": LOW_LOAD_SECONDS,
            "target_interactive_requests": TARGET_INTERACTIVE_REQUESTS,
            "minimum_measurement_seconds": MIN_MEASUREMENT_SECONDS,
            "p99_note": "0.1 req/s is a low-load control; its P99 is exploratory.",
        },
        "warmup": {
            "path": "warmup.jsonl",
            "request_count": len(warmup),
            "request_rate": WARMUP_REQUESTS_PER_SECOND,
            "max_output_length": 512,
            "cache_policy": "unique cache_salt for every invocation",
        },
    }
    (output_dir / "matrix.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build_matrix(args.output_dir), indent=2))


if __name__ == "__main__":
    main()
