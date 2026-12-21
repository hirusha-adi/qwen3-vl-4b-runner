"""Measure one-shot and persistent qvl from Python. Write per-request CSV to stdout."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from qvl_worker import Worker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from vision import newspaper_fixture
from workloads import PREFIX, check_response

FIELDS = ("interface", "mode", "task", "trial", "temperature", "seed", "finish", "input_tokens",
          "output_tokens", "load_ms", "image_ms", "prefill_ms", "decode_ms", "decode_tps", "server_ms",
          "wall_ms", "wall_tps", "mapped_mib", "projector", "output_sha256")
COMMON = ("prose", "code", "headline")
STORY = "Write a long, imaginative story about a lighthouse on a floating island. Include dialogue and a surprise."
HEADLINE = "A Powdery Surface Is Closely Explored"
EXTRACTION = ("Extract the main headline with original capitalization. Classify the document using kind 1 "
              "for a newspaper or 2 for a magazine. Set issue to null.")
SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "kind": {"type": "integer", "enum": [1, 2]},
        "issue": {"type": ["integer", "null"], "minimum": 1, "maximum": 999},
    },
    "required": ["headline", "kind", "issue"],
    "additionalProperties": False,
}


def field(pattern, log):
    match = re.search(pattern, log, re.M)
    if not match:
        raise ValueError(f"Missing {pattern} in qvl diagnostics\n{log}")
    return float(match[1])


def options(args, mode):
    flags = ["-c", str(args.context), "--reserve", str(args.reserve)]
    if args.batch:
        flags += ["--batch", str(args.batch)]
    return flags + (["--fast"] if mode == "fast" else [])


def workload(task, build):
    if task.startswith("story"):
        kw = {"max_tokens": 129, "temperature": int(task.split("_")[1]) / 100, "seed": 42}
        return STORY, kw
    if task in ("prompted", "schema", "sampled_schema", "vision_schema"):
        prompt = EXTRACTION
        kw = {"max_tokens": 96}
        if task == "vision_schema":
            kw["image"] = newspaper_fixture(build)
        else:
            prompt += "\n\nNewspaper clipping\n" + HEADLINE
        if task == "prompted":
            # Match the exact model input from worker.cpp, without the token filter.
            prompt += "\n\nRespond only with compact JSON matching this schema. Use the given property order.\n"
            prompt += json.dumps(SCHEMA, separators=(",", ":"))
        else:
            kw["json_schema"] = SCHEMA
        if task == "sampled_schema":
            kw.update(temperature=0.75, seed=42)
        return prompt, kw
    prompt = (ROOT / "tests/prompts" / (task + ".txt")).read_text()
    kw = {"max_tokens": PREFIX.get(task, 512)}
    if task == "headline":
        kw["image"] = newspaper_fixture(build)
    return prompt, kw


def validate_extraction(text, finish):
    obj = json.loads(text)
    expected = {"headline": HEADLINE, "kind": 1, "issue": None}
    if finish != "stop" or obj != expected or type(obj["kind"]) is not int:
        raise ValueError(f"Unexpected extraction ({finish}): {text!r}")


def check_match(baseline, task, prompt_tokens, count, digest):
    signature = int(prompt_tokens), int(count), digest
    if signature != baseline.setdefault(task, signature):
        raise ValueError(f"Output or token counts changed for {task}")


def record(write, baseline, interface, mode, task, trial, kw, result, wall, log, load=""):
    text, finish = result["text"], result["finish_reason"]
    count, timing = result["output_tokens"], result["timing"]
    if finish not in ("stop", "length") or not text or count < 2:
        raise ValueError(f"{mode} {task} failed: {result}")
    if task in PREFIX or task.startswith("story"):
        if count != kw["max_tokens"] or finish != "length":
            raise ValueError(f"Short prefix for {task}: {result}")
    elif task == "headline":
        if finish != "stop":
            raise ValueError("Incomplete headline")
        check_response(task, None, text)
    else:
        validate_extraction(text, finish)
    digest = hashlib.sha256(text.encode()).hexdigest()
    check_match(baseline, task, result["input_tokens"], count, digest)
    decode = timing["decode_ms"]
    tps = (count - 1) * 1000 / decode
    device = re.findall(r"Loaded persistent vision projector on (CPU|GPU)", log)
    row = (interface, mode, task, trial, kw.get("temperature", 0), kw.get("seed", ""), finish,
           result["input_tokens"], count, load, timing["image_ms"], timing["prefill_ms"], decode, tps,
           timing.get("total_ms", ""), wall, count * 1000 / wall, field(r"mapped ([\d.]+) MiB", log),
           device[-1] if device and "image" in kw else "", digest)
    write(row)
    print(f"{interface} {mode} {task} {trial}: {tps:.2f} tok/s, {wall:.1f} ms", file=sys.stderr, flush=True)


def standalone(args, write, baseline, mode, task, trial):
    prompt, kw = workload(task, args.build)
    cmd = [args.binary, *options(args, mode), "-n", str(kw["max_tokens"]), "-p", prompt]
    if "image" in kw:
        cmd += ["--image", kw["image"]]
    start = time.perf_counter()
    run = subprocess.run(cmd, capture_output=True, cwd=ROOT)
    wall = (time.perf_counter() - start) * 1000
    log = run.stderr.decode()
    if run.returncode:
        raise RuntimeError(log)
    count = int(field(r"generated=(\d+)", log)) + 1
    rate = field(r"decode=([\d.]+) tok/s", log)
    # The CLI reports its rate rounded to two decimal places.
    timing = {"image_ms": field(r"image_encode=([\d.]+)", log) if "image" in kw else 0,
              "prefill_ms": field(r"ttft=([\d.]+)", log), "decode_ms": (count - 1) * 1000 / rate}
    result = {"text": run.stdout.removesuffix(b"\n").decode(), "output_tokens": count,
              "input_tokens": int(field(r"prompt=(\d+)", log)), "timing": timing,
              "finish_reason": "length" if count == kw["max_tokens"] else "stop"}
    record(write, baseline, "cli", mode, task, trial, kw, result, wall, log, field(r"^load=([\d.]+)", log) * 1000)


def cancellation(worker, write, mode, trial, log):
    # Time the control message through the final reply, excluding the initial wait.
    request_id = f"cancel-{trial}"
    worker.submit(request_id, "List the first 1000 integers, one per line.", max_tokens=800)
    time.sleep(0.3)
    start = time.perf_counter()
    worker.cancel(request_id)
    result = worker.read()
    wall = (time.perf_counter() - start) * 1000
    if result["finish_reason"] != "cancelled" or result["output_tokens"] < 1 or result["text"]:
        raise ValueError(f"Did not cancel active decoding: {result}")
    timing = result["timing"]
    write(("worker", mode, "cancel", trial, 0, "", "cancelled", result["input_tokens"],
           result["output_tokens"], "", 0, timing["prefill_ms"], timing["decode_ms"], "",
           timing["total_ms"], wall, "", field(r"mapped ([\d.]+) MiB", log), "", ""))
    print(f"{mode} cancel {trial}: {wall:.1f} ms", file=sys.stderr, flush=True)


def persistent(args, write, baseline, mode):
    tasks = ("prose", "headline", "code", "prompted", "schema", "sampled_schema", "vision_schema",
             "story_0", "story_65", "story_75", "story_80")
    cases = [(task, *workload(task, args.build)) for task in tasks]
    with tempfile.NamedTemporaryFile() as diagnostics:
        path = Path(diagnostics.name)
        start = time.perf_counter()
        with Worker(*options(args, mode), binary=args.binary, stderr=diagnostics) as worker:
            try:
                # Trial zero includes startup on the first task and lazy image initialization on the second.
                for trial in range(args.repeats + 1):
                    for task, prompt, kw in cases:
                        first = trial == 0 and task == tasks[0]
                        if not first:
                            start = time.perf_counter()
                        result = worker.generate(f"{task}-{trial}", prompt, **kw)
                        wall = (time.perf_counter() - start) * 1000
                        log = path.read_text()
                        load = field(r"worker ready load=([\d.]+)", log) * 1000 if first else ""
                        record(write, baseline, "worker", mode, task, trial, kw, result, wall, log, load)
                    cancellation(worker, write, mode, trial, log)
            finally:
                print(path.read_text(), file=sys.stderr, flush=True)


def report(path):
    groups = defaultdict(list)
    baseline = {}
    with path.open() as csv_file:
        for row in csv.DictReader(csv_file):
            if row["task"] != "cancel":
                check_match(baseline, row["task"], row["input_tokens"], row["output_tokens"],
                            row["output_sha256"])
            if row["trial"] != "0":
                config = (row["context"], row["batch"], row["reserve_mib"])
                groups[row["task"], row["interface"], row["mode"], config].append(row)
    print("Task             Interface Mode     Ctx Batch Reserve Runs  Decode tok/s   Wall ms")
    for (task, interface, mode, config), rows in sorted(groups.items()):
        context, batch, reserve = config
        wall = median(float(row["wall_ms"]) for row in rows)
        rates = [float(row["decode_tps"]) for row in rows if row["decode_tps"]]
        speed = f"{median(rates):.2f}" if rates else "-"
        print(f"{task:16} {interface:9} {mode:6} {context:>5} {batch:>5} {reserve:>7} "
              f"{len(rows):4} {speed:>13} {wall:9.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--reserve", type=int, default=320)
    parser.add_argument("--only", choices=["cli", "worker"])
    parser.add_argument("--mode", choices=["plain", "fast"])
    parser.add_argument("--report", type=Path, help="Verify a saved CSV and print medians excluding trial zero")
    args = parser.parse_args()
    if args.report:
        report(args.report)
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.build = args.build.resolve()
    args.binary = args.build / "bin/qvl"
    modes = [args.mode] if args.mode else ["plain", "fast"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("context", "batch", "reserve_mib", *FIELDS))

    def write(row):
        values = (args.context, args.batch or "auto", args.reserve, *row)
        writer.writerow(round(v, 3) if isinstance(v, float) else v for v in values)
        sys.stdout.flush()

    baseline = {}
    if args.only != "worker":
        for trial in range(1, args.repeats + 1):
            for task in COMMON:
                for mode in modes:
                    standalone(args, write, baseline, mode, task, trial)
    if args.only != "cli":
        for mode in modes:
            persistent(args, write, baseline, mode)


if __name__ == "__main__":
    main()
