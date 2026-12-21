"""One deterministic retrieval smoke test with a long chat prompt."""

from pathlib import Path
from random import Random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def archive():
    rng = Random(5)
    lines = ["Read the whole archive and answer the question at the end.\n"]
    for i in range(1350):
        if i == 431:
            lines.append("Special instruction from the archivist. The secret animal for "
                         "Project HORIZON is QUOKKA. Keep this entry on file.\n")
        colour = rng.choice(["red", "purple", "green", "blue", "white"])
        item = rng.choice(["maps", "letters", "notes", "postcards", "books"])
        office = rng.choice(["east", "west", "south", "north"])
        season = rng.choice(["summer", "winter", "spring", "autumn"])
        lines.append(f"Record {i:04d} - A {colour} box of {item} arrived at the {office} "
                     f"office during {season}.\n")
    lines.append("Question: What is the secret animal for Project HORIZON? Return just the name in uppercase.")
    return "".join(lines)


if __name__ == "__main__":
    result = subprocess.run([ROOT / "build/bin/qvl", "-n", "16", *sys.argv[1:]], cwd=ROOT,
                            input=archive(), text=True, stdout=subprocess.PIPE, check=True)
    if result.stdout.strip() != "QUOKKA":
        sys.exit(f"Unexpected answer: {result.stdout!r}")
    print("PASS retrieved QUOKKA")
