"""Collect an unpaged reference, then compare fixed-continuation logprobs on paged servers."""

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import metadata, report, require


def http(base, endpoint, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        base + endpoint, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def common_args(args):
    extra = json.loads(args.extra_args_json)
    require(
        isinstance(extra, list) and all(isinstance(s, str) for s in extra),
        "extra args must be a JSON list of strings",
    )
    fixed = [
        "--model-path",
        args.model,
        "--device",
        "npu",
        "--dtype",
        "bfloat16",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tp-size",
        "1",
        "--ep-size",
        "1",
        "--pp-size",
        "1",
        "--dp-size",
        "1",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--disable-radix-cache",
        "--disable-shared-experts-fusion",
        "--max-running-requests",
        "1",
        "--context-length",
        "4096",
        "--chunked-prefill-size",
        "512",
        "--max-total-tokens",
        "8192",
    ]
    reserved = {s for s in fixed if s.startswith("--")} | {
        "--enable-paged-experts",
        "--paged-experts-num-resident",
        "--cpu-offload-gb",
        "--enable-deterministic-inference",
        "--enable-eplb",
        "--speculative-algorithm",
    }
    require(
        not any(s.split("=", 1)[0] in reserved for s in extra),
        "extra args override a controlled setting",
    )
    return fixed + extra


@contextlib.contextmanager
def server(args, label, k, output, result):
    base = f"http://127.0.0.1:{args.port}"
    # Refuse an occupied port before launching; never send test requests to another server.
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
    command = [sys.executable, "-m", "sglang.launch_server", *common_args(args)]
    if k is None:
        if args.reference_cpu_offload_gb:
            command += ["--cpu-offload-gb", str(args.reference_cpu_offload_gb)]
    else:
        command += ["--enable-paged-experts", "--paged-experts-num-resident", str(k)]
    trace = output / f"{label}-waves.jsonl"
    require(
        not trace.exists(),
        f"Trace already exists: {trace}; use a fresh output directory",
    )
    env = os.environ.copy()
    env["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] = "1"
    if k is not None:
        env["PAGED_CHECK_TRACE"] = str(trace)
        env["PYTHONPATH"] = (
            str(Path(__file__).resolve().parent / "hooks")
            + os.pathsep
            + env.get("PYTHONPATH", "")
        )
    else:
        env.pop("PAGED_CHECK_TRACE", None)
    log_path = output / f"{label}-server.log"
    record = {
        "label": label,
        "command": command,
        "log": str(log_path),
        "trace": str(trace),
    }
    result.setdefault("servers", []).append(record)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while True:
                require(
                    process.poll() is None, f"{label}: server exited; see {log_path}"
                )
                try:
                    with urllib.request.urlopen(
                        base + "/health", timeout=5
                    ) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    pass
                require(
                    time.monotonic() < deadline,
                    f"{label}: startup timed out; see {log_path}",
                )
                time.sleep(2)
            record["server_info"] = http(base, "/get_server_info")
            yield base, trace
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)


def generate(base, text, count):
    response = http(
        base,
        "/generate",
        {
            "text": text,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": count,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": 0,
        },
    )
    meta = response["meta_info"]
    prompt = [entry[1] for entry in meta["input_token_logprobs"]]
    generated = [entry[1] for entry in meta["output_token_logprobs"]]
    generated_logprobs = [entry[0] for entry in meta["output_token_logprobs"]]
    require(
        all(v is not None and math.isfinite(v) for v in generated_logprobs),
        "Missing/nonfinite generated logprob",
    )
    require(
        len(prompt) == meta["prompt_tokens"],
        "Server did not return every prompt token ID",
    )
    require(
        len(generated) == count,
        "Server did not generate the requested number of tokens",
    )
    return {
        "prompt_ids": prompt,
        "generated_ids": generated,
        "generated_logprobs": generated_logprobs,
        "text": response.get("text"),
        "prompt_tokens": len(prompt),
    }


def score(base, sample):
    continuation = sample["generated_ids"]
    response = http(
        base,
        "/generate",
        {
            "input_ids": sample["prompt_ids"] + continuation,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            "return_logprob": True,
            "logprob_start_len": 0,
        },
    )
    entries = response["meta_info"]["input_token_logprobs"][-len(continuation) :]
    require(
        [entry[1] for entry in entries] == continuation,
        "Scoring returned different continuation IDs",
    )
    values = [entry[0] for entry in entries]
    require(
        all(v is not None and math.isfinite(v) for v in values),
        "Missing/nonfinite continuation logprob",
    )
    return values


def max_difference(left, right):
    require(
        len(left) == len(right) and len(left) > 0, "Logprob lengths differ or are empty"
    )
    return max(abs(a - b) for a, b in zip(left, right))


def trace_rows(path, offset):
    require(
        path.exists(), "No executor trace: sitecustomize instrumentation was not loaded"
    )
    with path.open() as stream:
        stream.seek(offset)
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["reference", "paged"])
    parser.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--ks", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--reference-cpu-offload-gb", type=float, default=20)
    parser.add_argument("--extra-args-json", default="[]")
    parser.add_argument("--port", type=int, default=31018)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--long-repeats", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--logprob-atol", type=float)
    args = parser.parse_args()
    if min(args.new_tokens, args.long_repeats, *args.ks) < 1 or args.repeats < 2:
        parser.error("counts must be positive and repeats must be at least two")
    if args.mode == "paged" and (
        not args.baseline
        or args.logprob_atol is None
        or not math.isfinite(args.logprob_atol)
        or args.logprob_atol < 0
    ):
        parser.error(
            "paged mode needs --baseline and a finite nonnegative --logprob-atol"
        )
    if (
        not math.isfinite(args.reference_cpu_offload_gb)
        or args.reference_cpu_offload_gb < 0
    ):
        parser.error(
            "reference CPU offload must be nonnegative; use 0 for fully resident"
        )
    os.environ["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] = "1"
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / ("baseline.json" if args.mode == "reference" else "model.json")
    require(
        not target.exists(),
        f"Result already exists: {target}; use a fresh output directory",
    )
    with report(target, "full_model", args) as result:
        result["environment"] = metadata()
        configuration = {
            "model": args.model,
            "server_args": common_args(args),
            "new_tokens": args.new_tokens,
            "long_repeats": args.long_repeats,
        }
        result["configuration"] = configuration
        prompts = [
            "The capital of France is",
            "Two plus two equals",
            "def fibonacci(n):",
            "The ocean is blue because",
            "Read the following notes and summarize them.\n"
            + "The research team records the weather, checks the instruments, and compares the observations every morning.\n"
            * args.long_repeats,
        ]
        cases = result["cases"] = []
        if args.mode == "reference":
            with server(args, "reference", None, output, result) as (base, _):
                for index, prompt in enumerate(prompts):
                    sample = generate(base, prompt, args.new_tokens)
                    scores = [score(base, sample) for _ in range(args.repeats)]
                    case = {
                        "name": f"prompt-{index}",
                        "sample": sample,
                        "scores": scores,
                        "noise_max_abs": max(
                            max_difference(scores[0], row) for row in scores[1:]
                        ),
                    }
                    cases.append(case)
            result["noise_max_abs"] = max(case["noise_max_abs"] for case in cases)
            result["status"] = "baseline_collected"
        else:
            baseline = json.loads(Path(args.baseline).read_text())
            require(
                baseline["status"] == "baseline_collected",
                "Reference collection did not finish",
            )
            require(
                baseline["configuration"] == configuration,
                "Baseline model or shared server configuration differs",
            )
            require(
                len(baseline["cases"]) == len(prompts), "Baseline prompt count differs"
            )
            for key in (
                "sha",
                "python_diff_sha256",
                "torch",
                "torch_npu",
                "environment",
            ):
                require(
                    baseline["environment"][key] == result["environment"][key],
                    f"Baseline environment differs: {key}",
                )
            require(
                baseline["noise_max_abs"] <= args.logprob_atol,
                "Reference noise exceeds chosen tolerance; investigate before paged comparison",
            )
            result["baseline"] = str(Path(args.baseline).resolve())
            for k in dict.fromkeys(args.ks):
                with server(args, f"K{k}", k, output, result) as (base, trace):
                    for index, (prompt, ref) in enumerate(
                        zip(prompts, baseline["cases"])
                    ):
                        offset = trace.stat().st_size if trace.exists() else 0
                        generated = generate(base, prompt, args.new_tokens)
                        waves = trace_rows(trace, offset)
                        require(waves, "No paging calls were observed")
                        require(
                            all(row["K"] == k and row["E"] > k for row in waves),
                            "Need explicit K<E in every measured MoE layer",
                        )
                        max_waves = max(row["waves"] for row in waves)
                        if index == len(prompts) - 1:
                            require(
                                any(
                                    row["waves"] > 1 and row["tokens"] > 1
                                    for row in waves
                                ),
                                "Long prompt did not exercise multi-wave prefill",
                            )
                        scores = score(base, ref["sample"])
                        error = max_difference(scores, ref["scores"][0])
                        record = {
                            "K": k,
                            "name": ref["name"],
                            "generated": generated,
                            "greedy_ids_match": generated["generated_ids"]
                            == ref["sample"]["generated_ids"],
                            "fixed_continuation_logprobs": scores,
                            "logprob_max_abs": error,
                            "reference_noise_max_abs": ref["noise_max_abs"],
                            "max_waves": max_waves,
                            "executor_calls": len(waves),
                            "expert_page_ins": sum(row["loads"] for row in waves),
                        }
                        cases.append(record)
                        require(
                            error <= args.logprob_atol,
                            f"K={k}, {ref['name']}: logprob error {error} exceeds {args.logprob_atol}",
                        )
            result["comparison"] = (
                "Fixed continuation logprobs; greedy token agreement reported separately"
            )


if __name__ == "__main__":
    main()
