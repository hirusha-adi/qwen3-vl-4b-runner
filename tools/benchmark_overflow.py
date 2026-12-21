"""Check output parity and measure decode entirely beyond the initial 1,024 KV rows."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
import time

from qvl_worker import ROOT, Worker

sys.path.insert(0, str(ROOT / "tests"))
from long_context import archive


def prompts(pressure):
    # Retain the original task and extend its example input by two tokens per number.
    code = (ROOT / "tests/prompts/fibonacci.txt").read_text()
    for size in ((1792, 2304, 2816) if pressure else (1024, 1280, 1792)):
        yield f"code-{size}", code.replace("\n7 ", "\n" + "7 " * ((size - 512) // 2) + "7 ", 1), 0
    if pressure:
        return
    notes = "\n".join(archive().splitlines()[1:55])
    story = f"Use these archival records as inspiration.\n{notes}\nWrite a detailed 800-word mystery set in the archive."
    yield "story", story, 0
    yield "story-075", story, 0.75


def run(args):
    refs = {}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("mode", "task", "trial", "initial", "input_tokens", "output_tokens", "ram_mib",
                     "mapped_weights_mib", "prefill_ms", "decode_ms", "decode_tps", "wall_ms", "sha256"))
    pressure = args.pressure_reserve is not None
    configs = [("reference", 2048, []), ("auto", 1024, ["--fast"]),
               ("offload", 1024, ["--fast", "--kv-offload"])]
    if pressure:
        configs = [(f"reserve-{args.pressure_reserve}", 1024, ["--fast"])]
    for mode, initial, flags in configs:
        with tempfile.NamedTemporaryFile() as diagnostics:
            path = Path(diagnostics.name)
            reserve = args.pressure_reserve if pressure else 320
            with Worker("-c", str(initial), "--reserve", str(reserve), *flags, stderr=diagnostics,
                        binary=args.build / "bin/qvl") as worker:
                try:
                    for task, prompt, temp in prompts(pressure):
                        rates = []
                        for i in range(args.repeats + 1):
                            start = time.perf_counter()
                            reply = worker.generate(f"{task}-{i}", prompt, max_tokens=257, temperature=temp, seed=42)
                            wall = 1000 * (time.perf_counter() - start)
                            n = reply["input_tokens"]
                            if not (1024 <= n <= (2816 if pressure else 1792) and reply["output_tokens"] == 257
                                    and reply["finish_reason"] == "length"):
                                raise ValueError(f"Unexpected response for {task}: {reply!r}")
                            digest = hashlib.sha256(reply["text"].encode()).hexdigest()
                            if refs.setdefault(task, (n, digest)) != (n, digest):
                                raise ValueError(f"Answer changed in {mode} {task} trial {i}")
                            log = path.read_text()
                            weights = float(re.search(r"mapped ([\d.]+) MiB", log)[1])
                            ram = 0.0
                            if mode != "reference":
                                grow = re.findall(r"KV growth 1024 -> (\d+) rows, .*? ([\d.]+) MiB in RAM", log)
                                if not grow or int(grow[-1][0]) != n + 256:
                                    raise ValueError(f"Missing cache growth for {task}")
                                ram = float(grow[-1][1])
                                if mode == "offload" and not ram:
                                    raise ValueError("Expected cache offload to RAM")
                            t = reply["timing"]
                            rate = 256000 / t["decode_ms"]
                            writer.writerow((mode, task, i, initial, n, 257, ram, weights, round(t["prefill_ms"], 3),
                                             round(t["decode_ms"], 3), round(rate, 3), round(wall, 3), digest))
                            sys.stdout.flush()
                            if i:
                                rates.append(rate)
                        print(f"{mode} {task}: {median(rates):.2f} tok/s, {ram:.1f} MiB KV in RAM",
                              file=sys.stderr, flush=True)
                finally:
                    print(path.read_text(), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pressure-reserve", type=int, metavar="MIB",
                        help="Run just the 2048, 2560 and 3072-row fast tests with this desktop reserve")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args)
