"""Check Qwen3-VL-4B-Instruct on CUDA, optionally comparing against CPU llama.cpp."""

import argparse
from pathlib import Path
import re
import runpy
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/bin"
MODEL = ROOT / "models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf"
LINE = "The quick brown fox jumps over the lazy dog.\n"
LINE_IDS = [785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 624]


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def test(args, tmp):
    ids, actual, ref = tmp / "prompt.ids", tmp / "actual.f32", tmp / "ref.f32"
    compare = runpy.run_path(str(ROOT / "tools/compare.py"))
    cmd = [args.qvl.resolve()]
    if args.model != MODEL:
        cmd.extend(["-m", args.model.resolve()])

    def generate(*options):
        result = subprocess.run(cmd + list(options), cwd=ROOT, capture_output=True)
        log = result.stderr.decode(errors="replace")
        print(log, end="", flush=True)
        check(result.returncode == 0, f"qvl failed with status {result.returncode}")
        return result.stdout, log

    chat_ids = tmp / "chat.ids"
    _, log = generate("-p", "Hello", "-n", "1", "--ids", chat_ids)
    check(" kv=16 " in log, "Expected FP16 cache by default")
    for invalid in (["--kv", "4"], ["--kv", "8"], ["--compact"]):
        run = subprocess.run(cmd + invalid + ["-p", "Hello", "-n", "1"], cwd=ROOT, capture_output=True)
        check(run.returncode != 0, f"Lossy option still enabled: {invalid}")
    check(list(map(int, chat_ids.read_text().split())) ==
          [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198], "Unexpected Instruct template")
    leading = tmp / "leading.ids"
    generate("-p", "\nHello", "-n", "1", "--ids", leading)
    check(list(map(int, leading.read_text().split())) ==
          [151644, 872, 271, 9707, 151645, 198, 151644, 77091, 198], "Unmerged template newline")
    print("PASS single-turn chat template, leading whitespace and FP16 policy", flush=True)

    raw = ["--raw", "-p", LINE * 4 + "The quick brown fox", "-n", "16",
           "--ctx", "256", "--kv", "16", "--batch", "8"]
    plain, _ = generate(*raw, "--draft", "0", "--ids", ids, "--logits", actual)
    check(list(map(int, ids.read_text().split())) == LINE_IDS * 4 + LINE_IDS[:4], "Unexpected prompt IDs")
    check(plain.startswith(b" jumps over the lazy dog."), f"Unexpected continuation {plain!r}")
    logits = compare["read_logits"](actual)
    check(len(logits) == 151936, "Expected one complete logit row")
    check(max(range(len(logits)), key=logits.__getitem__) == LINE_IDS[4], "Wrong first-token argmax")

    drafted, log = generate(*raw, "--draft", "3")
    check(drafted == plain, f"Drafting changed output: {drafted!r} vs {plain!r}")
    match = re.search(r"accepted=(\d+)/(\d+)", log)
    check(match and 0 < int(match[1]) <= int(match[2]), "No prompt-copy tokens accepted")
    print("PASS prompt IDs, greedy continuation and draft equivalence", flush=True)

    # An incrementing number interrupts the copied suffix. This exercises
    # partial acceptance, cache truncation and subsequent verification.
    numbered = "".join(f"{i}. {LINE}" for i in range(1, 4)) + "4. The quick brown fox"
    mixed = ["--raw", "-p", numbered, "-n", "48", "--batch", "8"]
    baseline, _ = generate(*mixed, "--draft", "0")
    drafted, log = generate(*mixed, "--draft", "7")
    counts = re.search(r"accepted=(\d+)/(\d+)", log)
    check(counts and 0 < int(counts[1]) < int(counts[2]), "Expected both accepted and rejected drafts")
    check(baseline == drafted and b"5. The quick brown fox" in drafted, "Incorrect continuation after rollback")
    print("PASS mixed acceptance and rollback", flush=True)

    # The earlier INT4/packet path produced a loop on this prompt. Check full
    # responses as well as the shorter rollback fixture with the default cache.
    coding = ["-f", ROOT / "tests/prompts/fibonacci.txt", "-n", "513", "-c", "2048"]
    plain, _ = generate(*coding)
    drafted, log = generate(*coding, "--draft", "7")
    check(plain == drafted, "Drafting changed the coding response")
    check(re.search(r"accepted=[1-9]", log), "Expected accepted proposals in the coding test")
    print("PASS 513-token coding response parity", flush=True)

    if args.skip_ref or (args.ref is None and not (BIN / "qvl-ref").is_file()):
        print("SKIP llama.cpp reference")
        return
    subprocess.run([args.ref or BIN / "qvl-ref", args.model, ids, ref, "0"], check=True)
    metrics = compare["compare"](compare["read_logits"](ref), logits)
    print(metrics)
    # A short, high-confidence continuation with FP16 KV. Allow backend rounding differences.
    check(metrics["top1_match"], "Reference and runner disagree on the next token")
    check((metrics["cosine"] or 0) >= 0.98 and metrics["kl_ref_actual"] <= 0.05,
          "Reference logits differ beyond the smoke-test tolerance")
    print("PASS llama.cpp logit comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--qvl", type=Path, default=BIN / "qvl")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ref", type=Path, help="require this qvl-ref binary (auto-detected by default)")
    group.add_argument("--skip-ref", action="store_true")
    with tempfile.TemporaryDirectory(prefix="qvl-") as directory:
        test(parser.parse_args(), Path(directory))
