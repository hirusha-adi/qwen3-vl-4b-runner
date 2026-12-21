"""Measure complete responses and validate the requested output after every run."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess

from vision import newspaper_fixture

ROOT = Path(__file__).resolve().parents[1]


def check_response(name, source, output):
    if name == "rename":
        original = source.split(b"\n\n", 1)[1]
        if output != original.replace(b"inventory", b"stock"):
            raise ValueError("Expected exactly the requested rename")
        return

    records = json.loads(output)
    if name == "headline":
        words = "A Powdery Surface Is Closely Explored".split()
        expected = [{"position": i, "word": word} for i, word in enumerate(words, 1)]
        if records != expected or any(type(item["position"]) is not int for item in records):
            raise ValueError(f"Incorrect headline or word positions: {records}")
        return

    if not isinstance(records, list) or len(records) != 10:
        raise ValueError("Expected an array of ten stations")
    numbers = {"latitude", "longitude", "elevation_m"}
    for row in records:
        if (not isinstance(row, dict) or set(row) != {"city", "state"} | numbers
                or not all(isinstance(row[k], str) and row[k] for k in ("city", "state"))
                or not all(type(row[k]) in (int, float) for k in numbers)
                or not -90 <= row["latitude"] <= 90 or not -180 <= row["longitude"] <= 180):
            raise ValueError(f"Unexpected station schema or coordinates: {row}")
    if len({row["city"] for row in records}) != len(records):
        raise ValueError("Expected ten different cities")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--task", choices=("rename", "stations", "headline"),
                        help="Defaults to both text tasks. The headline task requires mmproj-F16.gguf.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for name in ([args.task] if args.task else ["rename", "stations"]):
        prompt = ROOT / "tests/prompts" / (name + ".txt")
        baseline = None
        for draft in (0, 7):
            rates = []
            build = args.build.resolve()
            command = [build / "bin/qvl", "-f", prompt, "--draft", str(draft),
                       "-n", "1024" if name == "stations" else "512"]
            if name == "headline":
                command.extend(["--image", newspaper_fixture(build)])
            else:
                command.extend(["-c", "2048"])
            for _ in range(args.repeats):
                run = subprocess.run(command, cwd=ROOT, capture_output=True)
                stats = run.stderr.decode()
                match = re.search(r"^run=.* decode=([\d.]+) .*", stats, re.M)
                if run.returncode or not match:
                    raise SystemExit(stats)
                check_response(name, prompt.read_bytes(), run.stdout)
                if baseline is None:
                    baseline = run.stdout
                elif run.stdout != baseline:
                    raise AssertionError(f"{name} draft={draft} changed the greedy response")
                print(name, match[0], flush=True)
                rates.append(float(match[1]))
            print(f"PASS {name} draft={draft} median={median(rates):.2f} tok/s", flush=True)


if __name__ == "__main__":
    main()
