#!/usr/bin/env python3
"""Analyze per-token latency during known long-prefill interference windows."""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence


# An interactive request at least this long is an organic long prefill. It is
# not an injected event, but it disturbs the traffic around it exactly like one,
# so a reference window containing one is not a clean baseline. This threshold
# exists because the measured mix now includes a 5% whole_repo_scan shape of
# roughly 105K-125K served tokens.
ORGANIC_LONG_PREFILL_TOKENS = 32768

# Default service objective for a coding-agent turn. A request is compliant only
# if it satisfies both bounds: reporting tail ITL and TTFT separately lets a
# topology look excellent on smoothness while taking a minute to answer.
SLO_TTFT_SECONDS = 5.0
SLO_ITL_P99_SECONDS = 0.100

# A disturbance counts as over once no further ITL sample exceeds the quiet-time
# P99 by this factor.
RECOVERY_THRESHOLD_MULTIPLIER = 1.5
RECOVERY_HORIZON_SECONDS = 60.0


def percentile(values: Sequence[float], percent: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percent / 100.0
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _milliseconds(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value * 1000.0, 3)


def _validate_result(trace, result):
    required = ("start_times", "ttfts", "itls", "input_lens", "output_lens", "errors")
    for field in required:
        if field not in result:
            raise ValueError("detailed result is missing '{}'".format(field))
        if len(result[field]) != len(trace):
            raise ValueError("trace/result length mismatch for '{}'".format(field))


def _token_intervals(start, ttft, itls):
    first_token = start + ttft
    token_time = first_token
    intervals = []
    for itl_index, itl in enumerate(itls):
        next_token = token_time + itl
        intervals.append((itl_index, token_time, next_token, itl))
        token_time = next_token
    return first_token, token_time, intervals


def _event_starts(trace, result):
    grouped = {}
    for index, row in enumerate(trace):
        if row.get("traffic_class") != "interference" or result["errors"][index]:
            continue
        group = row.get("burst_id", row.get("request_id", index))
        start = result["start_times"][index]
        grouped[group] = min(start, grouped.get(group, start))
    return [grouped[key] for key in sorted(grouped, key=str)]


def _organic_long_prefill_starts(trace, result, min_input_tokens):
    """Start times of interactive requests large enough to disturb a window.

    These are ordinary measured traffic, not injected events, so they never
    appear in _event_starts. They still perturb whatever window is used as the
    clean reference, which is why they are tracked separately.
    """
    starts = []
    for index, row in enumerate(trace):
        if row.get("traffic_class") != "interactive" or result["errors"][index]:
            continue
        served = result["input_lens"][index]
        nominal = row.get("input_length", 0)
        if max(served, nominal) >= min_input_tokens:
            starts.append(result["start_times"][index])
    return sorted(starts)


def _window_is_contaminated(window_start, window_end, organic_starts):
    return any(window_start <= start <= window_end for start in organic_starts)


def _overlapping_samples(intervals, window_start, window_end):
    return [
        (index, itl)
        for index, interval_start, interval_end, itl in intervals
        if interval_end >= window_start and interval_start <= window_end
    ]


def _ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def _slo_summary(trace, result, slo_ttft_seconds, slo_itl_p99_seconds):
    """Goodput: requests per second that met TTFT and tail ITL together.

    A topology that protects streaming smoothness while taking a minute to
    produce a first token is not serving anyone, and separate percentiles never
    say so. This does.
    """
    compliant = 0
    considered = 0
    ttft_failures = 0
    itl_failures = 0
    first_start = None
    last_end = None
    for index, row in enumerate(trace):
        if row.get("traffic_class") != "interactive" or result["errors"][index]:
            continue
        considered += 1
        start = result["start_times"][index]
        ttft = result["ttfts"][index]
        itls = result["itls"][index]
        _, token_time, _ = _token_intervals(start, ttft, itls)
        first_start = start if first_start is None else min(first_start, start)
        last_end = token_time if last_end is None else max(last_end, token_time)

        ttft_ok = ttft <= slo_ttft_seconds
        request_itl_p99 = percentile(itls, 99)
        itl_ok = request_itl_p99 is None or request_itl_p99 <= slo_itl_p99_seconds
        if not ttft_ok:
            ttft_failures += 1
        if not itl_ok:
            itl_failures += 1
        if ttft_ok and itl_ok:
            compliant += 1

    duration = None
    if first_start is not None and last_end is not None and last_end > first_start:
        duration = last_end - first_start
    return {
        "slo_ttft_seconds": slo_ttft_seconds,
        "slo_itl_p99_seconds": slo_itl_p99_seconds,
        "considered_requests": considered,
        "compliant_requests": compliant,
        "attainment": _ratio(compliant, considered),
        "ttft_violations": ttft_failures,
        "itl_violations": itl_failures,
        "measured_seconds": None if duration is None else round(duration, 3),
        "goodput_rps": None if duration is None else round(compliant / duration, 4),
    }


def _session_summary(trace, result):
    """Between-session spread, not just the aggregate percentile.

    Aggregate P99 is identical whether every session is served evenly or a few
    are starved, and "predictable latency across concurrent sessions" is the
    claim being tested.
    """
    sessions = {}
    for index, row in enumerate(trace):
        if row.get("traffic_class") != "interactive" or result["errors"][index]:
            continue
        key = row.get("session_id", "unspecified")
        stats = sessions.setdefault(key, {"ttfts": [], "itls": []})
        stats["ttfts"].append(result["ttfts"][index])
        stats["itls"].extend(result["itls"][index])

    mean_itls = []
    p99_ttfts = []
    for stats in sessions.values():
        if stats["itls"]:
            mean_itls.append(sum(stats["itls"]) / len(stats["itls"]))
        if stats["ttfts"]:
            p99_ttfts.append(percentile(stats["ttfts"], 99))
    mean_itls.sort()
    p99_ttfts = [value for value in p99_ttfts if value is not None]
    p99_ttfts.sort()

    median_itl = percentile(mean_itls, 50)
    worst_itl = mean_itls[-1] if mean_itls else None
    return {
        "sessions": len(sessions),
        "median_session_mean_itl_ms": _milliseconds(median_itl),
        "worst_session_mean_itl_ms": _milliseconds(worst_itl),
        "worst_to_median_itl_ratio": _ratio(worst_itl, median_itl),
        "median_session_p99_ttft_ms": _milliseconds(percentile(p99_ttfts, 50)),
        "worst_session_p99_ttft_ms": _milliseconds(p99_ttfts[-1] if p99_ttfts else None),
    }


def _recovery_summary(
    per_request_intervals,
    event_starts,
    quiet_itls,
    multiplier,
    horizon_seconds,
):
    """How long until the disturbance stops, not just how bad its peak was.

    A 200 ms blip and a 10 s outage can share a window percentile. They are not
    the same experience.
    """
    quiet_p99 = percentile(quiet_itls, 99)
    if quiet_p99 is None or not event_starts:
        return {
            "quiet_itl_p99_ms": _milliseconds(quiet_p99),
            "threshold_ms": None,
            "per_event_recovery_seconds": [],
            "max_recovery_seconds": None,
        }
    threshold = quiet_p99 * multiplier
    recoveries = []
    for event_start in event_starts:
        horizon_end = event_start + horizon_seconds
        last_violation_end = None
        for intervals in per_request_intervals:
            for _, interval_start, interval_end, itl in intervals:
                if interval_end < event_start or interval_start > horizon_end:
                    continue
                if itl > threshold:
                    if last_violation_end is None or interval_end > last_violation_end:
                        last_violation_end = interval_end
        recoveries.append(
            0.0 if last_violation_end is None
            else round(last_violation_end - event_start, 3)
        )
    return {
        "quiet_itl_p99_ms": _milliseconds(quiet_p99),
        "threshold_ms": _milliseconds(threshold),
        "per_event_recovery_seconds": recoveries,
        "max_recovery_seconds": max(recoveries) if recoveries else None,
    }


def _global_summary(trace, result):
    ttfts = []
    itls = []
    successful = 0
    for index, row in enumerate(trace):
        if row.get("traffic_class") != "interactive" or result["errors"][index]:
            continue
        successful += 1
        ttfts.append(result["ttfts"][index])
        itls.extend(result["itls"][index])
    return {
        "successful_interactive_requests": successful,
        "failed_requests": sum(bool(value) for value in result["errors"]),
        "ttft_p99_ms": _milliseconds(percentile(ttfts, 99)),
        "itl_p99_ms": _milliseconds(percentile(itls, 99)),
    }


def analyze_run(
    trace,
    result,
    interference_window_seconds=5.0,
    slo_ttft_seconds=SLO_TTFT_SECONDS,
    slo_itl_p99_seconds=SLO_ITL_P99_SECONDS,
    organic_long_prefill_tokens=ORGANIC_LONG_PREFILL_TOKENS,
):
    _validate_result(trace, result)

    event_starts = _event_starts(trace, result)
    organic_starts = _organic_long_prefill_starts(
        trace, result, organic_long_prefill_tokens
    )
    active_requests = set()
    affected_sample_keys = set()
    affected_itls = []
    interactive_itls = []
    interactive_ttfts = []
    quiet_itls = []
    per_request_intervals = []
    by_workload = {}

    for request_index, row in enumerate(trace):
        if row["traffic_class"] != "interactive" or result["errors"][request_index]:
            continue
        start = result["start_times"][request_index]
        ttft = result["ttfts"][request_index]
        itls = result["itls"][request_index]
        first_token, token_time, intervals = _token_intervals(start, ttft, itls)
        per_request_intervals.append(intervals)

        interactive_ttfts.append(ttft)
        interactive_itls.extend(itls)
        workload_stats = by_workload.setdefault(
            row.get("workload", "unspecified"),
            {"requests": 0, "ttfts": [], "itls": [], "e2els": []},
        )
        workload_stats["requests"] += 1
        workload_stats["ttfts"].append(ttft)
        workload_stats["itls"].extend(itls)
        workload_stats["e2els"].append(token_time - start)

        # Quiet-time samples exclude both injected windows and organic long
        # prefills, so the internal reference is not disturbed traffic. The
        # guard band extends backwards as well: a long prefill queues before its
        # recorded start time, and a stall that lands just before the marker
        # would otherwise enter the reference and raise the very threshold meant
        # to detect it.
        disturbance_starts = list(event_starts) + organic_starts
        for itl_index, interval_start, interval_end, itl in intervals:
            disturbed = any(
                interval_end >= disturbance_start - interference_window_seconds
                and interval_start <= disturbance_start + interference_window_seconds
                for disturbance_start in disturbance_starts
            )
            if not disturbed:
                quiet_itls.append(itl)

        for event_start in event_starts:
            if first_token <= event_start <= token_time:
                active_requests.add(request_index)
                window_end = event_start + interference_window_seconds
                for itl_index, interval_start, interval_end, itl in intervals:
                    key = (request_index, itl_index)
                    if interval_end >= event_start and interval_start <= window_end:
                        if key not in affected_sample_keys:
                            affected_sample_keys.add(key)
                            affected_itls.append(itl)

    contaminated_events = sum(
        1
        for event_start in event_starts
        if _window_is_contaminated(
            event_start, event_start + interference_window_seconds, organic_starts
        )
    )

    report = {
        "interactive_requests": sum(
            1 for row in trace if row["traffic_class"] == "interactive"
        ),
        "interference_requests": sum(
            1 for row in trace if row["traffic_class"] == "interference"
        ),
        "interference_window_seconds": interference_window_seconds,
        "active_decode_requests": len(active_requests),
        "affected_itl_samples": len(affected_itls),
        "affected_itl_p50_ms": _milliseconds(percentile(affected_itls, 50)),
        "affected_itl_p95_ms": _milliseconds(percentile(affected_itls, 95)),
        "affected_itl_p99_ms": _milliseconds(percentile(affected_itls, 99)),
        "interactive_itl_p99_ms": _milliseconds(percentile(interactive_itls, 99)),
        "interactive_ttft_p99_ms": _milliseconds(percentile(interactive_ttfts, 99)),
        "organic_long_prefills": {
            "threshold_tokens": organic_long_prefill_tokens,
            "count": len(organic_starts),
            "contaminated_event_windows": contaminated_events,
        },
        "slo": _slo_summary(trace, result, slo_ttft_seconds, slo_itl_p99_seconds),
        "session_spread": _session_summary(trace, result),
        "recovery": _recovery_summary(
            per_request_intervals,
            event_starts,
            quiet_itls,
            RECOVERY_THRESHOLD_MULTIPLIER,
            RECOVERY_HORIZON_SECONDS,
        ),
        "workloads": {},
    }
    for workload, values in sorted(by_workload.items()):
        report["workloads"][workload] = {
            "requests": values["requests"],
            "ttft_p99_ms": _milliseconds(percentile(values["ttfts"], 99)),
            "itl_p99_ms": _milliseconds(percentile(values["itls"], 99)),
            # End-to-end latency is what a caller waits for. TTFT dominates it
            # for short tool calls and ITL dominates it for long generations,
            # so neither alone describes the experience of a given shape.
            "e2el_p50_ms": _milliseconds(percentile(values["e2els"], 50)),
            "e2el_p99_ms": _milliseconds(percentile(values["e2els"], 99)),
        }
    return report


def compare_runs(
    baseline_trace,
    baseline_result,
    mixed_trace,
    mixed_result,
    interference_window_seconds=5.0,
    slo_ttft_seconds=SLO_TTFT_SECONDS,
    slo_itl_p99_seconds=SLO_ITL_P99_SECONDS,
    organic_long_prefill_tokens=ORGANIC_LONG_PREFILL_TOKENS,
):
    """Compare matched requests at the same decode phase across two runs."""
    _validate_result(baseline_trace, baseline_result)
    _validate_result(mixed_trace, mixed_result)

    baseline_by_id = {
        row["request_id"]: index
        for index, row in enumerate(baseline_trace)
        if row.get("traffic_class") == "interactive"
    }
    mixed_by_id = {
        row["request_id"]: index
        for index, row in enumerate(mixed_trace)
        if row.get("traffic_class") == "interactive"
    }
    if set(baseline_by_id) != set(mixed_by_id):
        raise ValueError("baseline and mixed interactive request IDs do not match")

    event_starts = _event_starts(mixed_trace, mixed_result)
    # Organic long prefills are ordinary measured traffic, not injected events,
    # so they never appear in event_starts. A reference window containing one is
    # not a clean baseline, and including it biases the amplification factor.
    baseline_organic = _organic_long_prefill_starts(
        baseline_trace, baseline_result, organic_long_prefill_tokens
    )
    mixed_organic = _organic_long_prefill_starts(
        mixed_trace, mixed_result, organic_long_prefill_tokens
    )
    mixed_samples = {}
    baseline_samples = {}
    active_request_ids = set()
    arrival_request_ids = set()
    mixed_arrival_ttfts = []
    baseline_arrival_ttfts = []
    excluded_baseline_windows = 0

    for request_id, mixed_index in mixed_by_id.items():
        baseline_index = baseline_by_id[request_id]
        if mixed_result["errors"][mixed_index] or baseline_result["errors"][baseline_index]:
            continue

        mixed_first, mixed_last, mixed_intervals = _token_intervals(
            mixed_result["start_times"][mixed_index],
            mixed_result["ttfts"][mixed_index],
            mixed_result["itls"][mixed_index],
        )
        baseline_first, _, baseline_intervals = _token_intervals(
            baseline_result["start_times"][baseline_index],
            baseline_result["ttfts"][baseline_index],
            baseline_result["itls"][baseline_index],
        )
        mixed_request_start = mixed_result["start_times"][mixed_index]

        for event_number, event_start in enumerate(event_starts):
            window_end = event_start + interference_window_seconds
            if event_start <= mixed_request_start <= window_end:
                if request_id not in arrival_request_ids:
                    arrival_request_ids.add(request_id)
                    mixed_arrival_ttfts.append(mixed_result["ttfts"][mixed_index])
                    baseline_arrival_ttfts.append(baseline_result["ttfts"][baseline_index])

            if not (mixed_first <= event_start <= mixed_last):
                continue
            active_request_ids.add(request_id)
            relative_decode_time = event_start - mixed_first
            baseline_window_start = baseline_first + relative_decode_time
            for itl_index, itl in _overlapping_samples(
                mixed_intervals, event_start, window_end
            ):
                mixed_samples[(request_id, itl_index)] = itl
            baseline_window_end = baseline_window_start + interference_window_seconds
            if _window_is_contaminated(
                baseline_window_start, baseline_window_end, baseline_organic
            ):
                excluded_baseline_windows += 1
                continue
            for itl_index, itl in _overlapping_samples(
                baseline_intervals,
                baseline_window_start,
                baseline_window_end,
            ):
                baseline_samples[(request_id, event_number, itl_index)] = itl

    mixed_values = list(mixed_samples.values())
    baseline_values = list(baseline_samples.values())
    mixed_p99_ms = _milliseconds(percentile(mixed_values, 99))
    baseline_p99_ms = _milliseconds(percentile(baseline_values, 99))
    mixed_ttft_p99_ms = _milliseconds(percentile(mixed_arrival_ttfts, 99))
    baseline_ttft_p99_ms = _milliseconds(percentile(baseline_arrival_ttfts, 99))

    return {
        "interference_window_seconds": interference_window_seconds,
        "bursts": len(event_starts),
        "baseline": _global_summary(baseline_trace, baseline_result),
        "mixed": _global_summary(mixed_trace, mixed_result),
        "organic_long_prefills": {
            "threshold_tokens": organic_long_prefill_tokens,
            "baseline_count": len(baseline_organic),
            "mixed_count": len(mixed_organic),
            "excluded_baseline_windows": excluded_baseline_windows,
        },
        "slo": {
            "baseline": _slo_summary(
                baseline_trace, baseline_result, slo_ttft_seconds, slo_itl_p99_seconds
            ),
            "mixed": _slo_summary(
                mixed_trace, mixed_result, slo_ttft_seconds, slo_itl_p99_seconds
            ),
        },
        "session_spread": {
            "baseline": _session_summary(baseline_trace, baseline_result),
            "mixed": _session_summary(mixed_trace, mixed_result),
        },
        "decode_interference": {
            # matched_requests is the concurrency this comparison is conditioned
            # on. A topology that admits fewer streams has fewer to protect, so
            # amplification is only comparable at comparable stream counts.
            "matched_requests": len(active_request_ids),
            "mixed_itl_samples": len(mixed_values),
            "baseline_itl_samples": len(baseline_values),
            "mixed_itl_p99_ms": mixed_p99_ms,
            "baseline_itl_p99_ms": baseline_p99_ms,
            "p99_amplification": _ratio(mixed_p99_ms, baseline_p99_ms),
        },
        "arrival_interference": {
            "matched_requests": len(arrival_request_ids),
            "mixed_ttft_p99_ms": mixed_ttft_p99_ms,
            "baseline_ttft_p99_ms": baseline_ttft_p99_ms,
            "p99_amplification": _ratio(mixed_ttft_p99_ms, baseline_ttft_p99_ms),
        },
    }


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--baseline-trace", type=Path)
    parser.add_argument("--baseline-result", type=Path)
    parser.add_argument("--mixed-trace", type=Path)
    parser.add_argument("--mixed-result", type=Path)
    parser.add_argument("--interference-window-seconds", type=float, default=5.0)
    parser.add_argument("--slo-ttft-seconds", type=float, default=SLO_TTFT_SECONDS)
    parser.add_argument(
        "--slo-itl-p99-seconds", type=float, default=SLO_ITL_P99_SECONDS
    )
    parser.add_argument(
        "--organic-long-prefill-tokens",
        type=int,
        default=ORGANIC_LONG_PREFILL_TOKENS,
        help="interactive prompts at least this long disturb a window like an "
        "injected event and disqualify it as a clean reference",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    comparison_paths = (
        args.baseline_trace,
        args.baseline_result,
        args.mixed_trace,
        args.mixed_result,
    )
    if any(comparison_paths):
        if not all(comparison_paths):
            parser.error("all four baseline/mixed paths are required for comparison")
        report = compare_runs(
            read_jsonl(args.baseline_trace),
            json.loads(args.baseline_result.read_text()),
            read_jsonl(args.mixed_trace),
            json.loads(args.mixed_result.read_text()),
            args.interference_window_seconds,
            args.slo_ttft_seconds,
            args.slo_itl_p99_seconds,
            args.organic_long_prefill_tokens,
        )
    else:
        if not args.trace or not args.result:
            parser.error("provide --trace/--result or all baseline/mixed paths")
        report = analyze_run(
            read_jsonl(args.trace),
            json.loads(args.result.read_text()),
            args.interference_window_seconds,
            args.slo_ttft_seconds,
            args.slo_itl_p99_seconds,
            args.organic_long_prefill_tokens,
        )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
