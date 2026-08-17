#!/usr/bin/env python3
"""Generate short mixed-only timed traces for adaptive capacity scouting."""

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

from metronome.generate_trace import TraceConfig, build_traces, write_jsonl
from metronome.matrix import build_warmup_trace


DEFAULT_G4_RATES = (0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0)

# Each rate gets base_seed + its index, so a phase is reproducible on its own
# and no two phases in a ladder draw the identical request sequence.
DEFAULT_BASE_SEED = 20260813


def _rate_directory(request_rate: float) -> str:
    return "rps-{}".format(format(request_rate, "g").replace(".", "p"))


def parse_rates(value: str) -> Tuple[float, ...]:
    rates = tuple(float(item) for item in value.split(",") if item.strip())
    if not rates or any(rate <= 0 for rate in rates):
        raise ValueError("rates must contain positive comma-separated numbers")
    if tuple(sorted(set(rates))) != rates:
        raise ValueError("rates must be strictly increasing and unique")
    return rates


def build_scout(
    output_dir: Path,
    rates: Sequence[float] = DEFAULT_G4_RATES,
    duration_seconds: int = 60,
    base_seed: int = DEFAULT_BASE_SEED,
) -> Dict[str, object]:
    if duration_seconds < 30:
        raise ValueError("scout duration must be at least 30 seconds")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "warmup.jsonl", build_warmup_trace())

    traces = []
    for index, request_rate in enumerate(rates):
        config = TraceConfig(
            duration_seconds=duration_seconds,
            interactive_rps=request_rate,
            seed=base_seed + index,
            session_count=32,
            burst_times=(duration_seconds / 3, duration_seconds * 2 / 3),
            burst_size=2,
            max_output_length=None,
            request_count=None,
        )
        rows = build_traces(config)["mixed"]
        directory = _rate_directory(request_rate)
        path = "{}/mixed.jsonl".format(directory)
        write_jsonl(output_dir / path, rows)
        traces.append(
            {
                "request_rate": request_rate,
                "directory": directory,
                "path": path,
                "request_count": len(rows),
                "interactive_requests": len(rows) - 4,
                "interference_requests": 4,
            }
        )

    manifest: Dict[str, object] = {
        "schema_version": 1,
        "mode": "fast-scout-mixed-only",
        "rates": list(rates),
        "duration_seconds": duration_seconds,
        "base_seed": base_seed,
        "warmup": {
            "path": "warmup.jsonl",
            "request_count": 64,
            "execution": "once-per-deployment",
        },
        "interference": {
            "burst_times": [duration_seconds / 3, duration_seconds * 2 / 3],
            "requests_per_burst": 2,
        },
        "traces": traces,
    }
    (output_dir / "scout.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--rates",
        default=",".join(format(rate, "g") for rate in DEFAULT_G4_RATES),
    )
    parser.add_argument("--duration-seconds", type=int, default=60)
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BASE_SEED,
        help="base seed; phase N uses seed + N",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build_scout(
                args.output_dir,
                parse_rates(args.rates),
                args.duration_seconds,
                args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
