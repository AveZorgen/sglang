"""Join serving counters with device kernel durations from an NPU trace.

python test/manual/ascend/paged_experts_profile/summarize.py /tmp/profile-c1/worker-PID
Run after trace_view.json has been produced by the profiler analysis.
"""

import argparse
import json
from pathlib import Path


def union_us(events):
    end = float("-inf")
    total = 0.0
    for event in sorted(events, key=lambda event: event["ts"]):
        start, stop = event["ts"], event["ts"] + event["dur"]
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(steps, trace):
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    # CANN traces use the kernel category for device tasks. CPU op durations
    # include submission and cannot substitute for device execution durations.
    kernels = [
        e
        for e in events
        if e.get("ph") == "X"
        and (
            "kernel" in e.get("cat", "").lower()
            or e.get("cat", "").lower() in ("aicore", "aivector")
        )
    ]
    spans = {
        e["name"]: e
        for e in events
        if e.get("ph") == "X" and e.get("name", "").startswith("paged_decode_step_")
    }
    output = []
    for step in steps:
        if not step["replay"]:
            output.append(dict(**step, timing_status="eager fallback"))
            continue
        span = spans[f"paged_decode_step_{step['step']}"]
        tasks = sorted(
            [
                e
                for e in kernels
                if span["ts"] <= e["ts"]
                and e["ts"] + e["dur"] <= span["ts"] + span["dur"]
            ],
            key=lambda e: e["ts"],
        )
        planners = [e for e in tasks if "plan_residency" in e["name"].lower()]
        if len(planners) != len(step["layers"]):
            raise ValueError(
                f"Step {step['step']}: found {len(planners)} device planners for {len(step['layers'])} layers. Inspect trace_view.json kernel categories and names."
            )
        rows = []
        all_moe = []
        for i, (layer, planner) in enumerate(
            zip(step["layers"], planners, strict=True)
        ):
            stop = (
                planners[i + 1]["ts"]
                if i + 1 < len(planners)
                else span["ts"] + span["dur"]
            )
            block = [e for e in tasks if planner["ts"] <= e["ts"] < stop]
            gather = [e for e in block if "gather_rows" in e["name"].lower()]
            gemm = [
                e
                for e in block
                if "groupedmatmul" in e["name"].lower().replace("_", "")
            ]
            if not gather or not gemm:
                raise ValueError(
                    f"Step {step['step']}, layer {layer['layer']}: missing gather or grouped-matmul device tasks. Inspect kernel names."
                )
            selected = [planner, *gather, *gemm]
            all_moe.extend(selected)
            rows.append(
                dict(
                    **layer,
                    planner_ms=planner["dur"] / 1000,
                    gather_ms=union_us(gather) / 1000,
                    gemm_ms=union_us(gemm) / 1000,
                    planner_start_us=planner["ts"],
                    gather_end_us=max(e["ts"] + e["dur"] for e in gather),
                    gemm_start_us=min(e["ts"] for e in gemm),
                    gemm_end_us=max(e["ts"] + e["dur"] for e in gemm),
                    gather_kernels=len(gather),
                    gemm_kernels=len(gemm),
                    between_moe_ms=(planner["ts"] - rows[-1]["gemm_end_us"]) / 1000
                    if rows
                    else None,
                )
            )
        device_span = (max(e["ts"] + e["dur"] for e in tasks) - tasks[0]["ts"]) / 1000
        output.append(
            dict(
                **{k: v for k, v in step.items() if k != "layers"},
                layers=rows,
                device_span_ms=device_span,
                other_device_tasks_ms=(union_us(tasks) - union_us(all_moe)) / 1000,
                gaps_between_device_tasks_ms=device_span - union_us(tasks) / 1000,
                timing_status="device kernel trace",
            )
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    traces = list(args.directory.rglob("trace_view.json"))
    if len(traces) != 1:
        parser.error(f"expected one analyzed trace_view.json, found {len(traces)}")
    if not (args.directory / "capture_complete.json").is_file():
        parser.error("capture window is incomplete")
    steps = [
        json.loads(line)
        for line in (args.directory / "steps.jsonl").read_text().splitlines()
    ]
    result = summarize(steps, json.loads(traces[0].read_text()))
    output = args.directory / "summary.json"
    output.write_text(json.dumps(result, indent=2))
    print(output)


if __name__ == "__main__":
    main()
