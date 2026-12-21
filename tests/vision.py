"""Read a known headline from the pinned llama.cpp image fixture."""

import argparse
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def newspaper_fixture(build):
    cache = (build / "CMakeCache.txt").read_text()
    source = re.search(r"^FETCHCONTENT_SOURCE_DIR_LLAMA_SRC:PATH=(.+)$", cache, re.MULTILINE)
    llama = Path(source[1]) if source else build / "_deps/llama_src-src"
    return llama / "tools/mtmd/tests/test-1-positive.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    build = args.build.resolve()
    command = [build / "bin/qvl", "--image", newspaper_fixture(build), "-p",
               "Read only the newspaper headline in this image.", "-n", "40"]
    for extra in ([], ["--batch", "64", "--no-graph"]):
        answer = subprocess.check_output(command + extra, cwd=ROOT, text=True)
        normalized = " ".join(answer.lower().split())
        if "a powdery surface is closely explored" not in normalized:
            raise AssertionError(f"Unexpected headline for {extra}: {answer!r}")
        print("PASS headline", extra, flush=True)


if __name__ == "__main__":
    main()
