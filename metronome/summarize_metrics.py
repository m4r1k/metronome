#!/usr/bin/env python3
"""Summarize vLLM, nvidia-smi dmon, and DCGM benchmark telemetry."""

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence


METRIC_RE = re.compile(r'^([^\s{]+)\{([^}]*)\}\s+([^\s]+)$')
ENGINE_RE = re.compile(r'engine="([^"]+)"')
GAUGES = {
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
}
COUNTERS = {
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:num_preemptions_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
}


def _finite_float(value: str) -> Optional[float]:
    try:
        parsed = float(value)
    except ValueError:
        return None
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return None
    return parsed


def summarize_vllm(path: Path) -> Dict[str, object]:
    scrapes = []
    current: Dict[str, Dict[str, float]] = {}
    first_counters = {}
    last_counters = {}

    def flush() -> None:
        if current:
            scrapes.append(current.copy())

    with path.open(encoding="utf-8", errors="replace") as source:
        for raw_line in source:
            line = raw_line.strip()
            if line.startswith("timestamp="):
                flush()
                current = {}
                continue
            match = METRIC_RE.match(line)
            if not match:
                continue
            name, labels, raw_value = match.groups()
            if name not in GAUGES and name not in COUNTERS:
                continue
            value = _finite_float(raw_value)
            if value is None:
                continue
            engine_match = ENGINE_RE.search(labels)
            engine = engine_match.group(1) if engine_match else "unlabeled"
            if name in GAUGES:
                current.setdefault(name, {})[engine] = value
            else:
                key = (name, engine)
                first_counters.setdefault(key, value)
                last_counters[key] = value
    flush()

    def peak_sum(metric: str) -> Optional[float]:
        values = [sum(snapshot.get(metric, {}).values()) for snapshot in scrapes]
        return max(values) if values else None

    kv_values = [
        value
        for snapshot in scrapes
        for value in snapshot.get("vllm:kv_cache_usage_perc", {}).values()
    ]
    kv_average = []
    for snapshot in scrapes:
        values = list(snapshot.get("vllm:kv_cache_usage_perc", {}).values())
        if values:
            kv_average.append(sum(values) / len(values))

    def counter_delta(metric: str) -> float:
        return sum(
            max(0.0, last_counters[key] - first)
            for key, first in first_counters.items()
            if key[0] == metric and key in last_counters
        )

    queries = counter_delta("vllm:prefix_cache_queries_total")
    hits = counter_delta("vllm:prefix_cache_hits_total")
    return {
        "scrapes": len(scrapes),
        "running_requests_peak": peak_sum("vllm:num_requests_running"),
        "waiting_requests_peak": peak_sum("vllm:num_requests_waiting"),
        "kv_cache_engine_peak": max(kv_values) if kv_values else None,
        "kv_cache_dp_average_peak": max(kv_average) if kv_average else None,
        "prefix_cache_queries_delta": queries,
        "prefix_cache_hits_delta": hits,
        "prefix_cache_hit_ratio": hits / queries if queries else None,
        "preemptions_delta": counter_delta("vllm:num_preemptions_total"),
        "prompt_tokens_delta": counter_delta("vllm:prompt_tokens_total"),
        "generation_tokens_delta": counter_delta("vllm:generation_tokens_total"),
    }


def summarize_dmon(path: Path) -> Dict[str, object]:
    header = None
    rows = []
    with path.open(encoding="utf-8", errors="replace") as source:
        for raw_line in source:
            line = raw_line.strip()
            if line.startswith("# gpu"):
                header = line[1:].split()
                continue
            if not line or line.startswith("#") or header is None:
                continue
            fields = line.split()
            if len(fields) != len(header):
                continue
            parsed = {}
            for name, raw_value in zip(header, fields):
                value = _finite_float(raw_value)
                if value is not None:
                    parsed[name] = value
            if parsed:
                rows.append(parsed)

    active = [row for row in rows if row.get("sm", 0.0) > 0]

    def maximum(field: str, values: Sequence[Dict[str, float]]) -> Optional[float]:
        present = [row[field] for row in values if field in row]
        return max(present) if present else None

    def mean(field: str, values: Sequence[Dict[str, float]]) -> Optional[float]:
        present = [row[field] for row in values if field in row]
        return sum(present) / len(present) if present else None

    return {
        "samples": len(rows),
        "active_samples": len(active),
        "sm_mean_percent": mean("sm", rows),
        "sm_peak_percent": maximum("sm", rows),
        "active_sm_mean_percent": mean("sm", active),
        "power_mean_w": mean("pwr", rows),
        "power_peak_w": maximum("pwr", rows),
        "active_power_mean_w": mean("pwr", active),
        "framebuffer_peak_mib": maximum("fb", rows),
        "pcie_rx_peak_mib_s": maximum("rxpci", rows),
        "pcie_tx_peak_mib_s": maximum("txpci", rows),
    }


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def summarize_dcgm(
    paths: Sequence[Path], start_time: str, end_time: str
) -> Dict[str, object]:
    start = _parse_time(start_time)
    end = _parse_time(end_time)
    values_by_metric: Dict[str, List[float]] = {}
    for path in paths:
        data = json.loads(path.read_text())
        for series in data.get("timeSeries", []):
            metric_type = series.get("metric", {}).get("type", "unknown/unknown")
            metric = metric_type.split("/")[-2]
            for point in series.get("points", []):
                timestamp = point.get("interval", {}).get("endTime")
                raw_value = point.get("value", {}).get("doubleValue")
                if timestamp is None or raw_value is None:
                    continue
                when = _parse_time(timestamp)
                if start <= when <= end:
                    values_by_metric.setdefault(metric, []).append(float(raw_value))
    return {
        metric: {
            "samples": len(values),
            "mean": sum(values) / len(values),
            "peak": max(values),
        }
        for metric, values in sorted(values_by_metric.items())
        if values
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-metrics", type=Path, required=True)
    parser.add_argument("--gpu-dmon", type=Path, required=True)
    parser.add_argument("--dcgm", type=Path, action="append", default=[])
    parser.add_argument("--start-time")
    parser.add_argument("--end-time")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.dcgm and (not args.start_time or not args.end_time):
        parser.error("--start-time and --end-time are required with --dcgm")

    report = {
        "vllm": summarize_vllm(args.vllm_metrics),
        "gpu_dmon": summarize_dmon(args.gpu_dmon),
    }
    if args.dcgm:
        report["dcgm"] = summarize_dcgm(args.dcgm, args.start_time, args.end_time)
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
