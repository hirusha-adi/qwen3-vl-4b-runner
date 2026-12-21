"""Compare qvl, pinned llama.cpp and the installed Ollama tag on a single 512-token prompt."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf"
PROMPT = ROOT / "tests/prompts/fibonacci.txt"
TAG = "qwen3-vl:4b-instruct-q4_K_M"
RUN = re.compile(r"^run=\d+ prompt=512 prefill=([\d.]+) .*generated=128 decode=([\d.]+) ", re.M)


def report(name, trials):
    prefill, decode = zip(*trials)
    print(f"{name} median over {len(trials)} runs  prefill={median(prefill):.1f} tok/s  "
          f"decode={median(decode):.2f} tok/s", flush=True)


def native(cmd, repeats, label=None):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith(("run=", "load=")) or "weights GPU" in line or "offloaded" in line:
            print(line)
    trials = [(float(p), float(d)) for p, d in RUN.findall(proc.stdout)]
    if proc.returncode or len(trials) != repeats:
        raise SystemExit(f"{cmd[0]} failed or returned unexpected token counts\n{proc.stdout}")
    report(label or cmd[0].name, trials)


def api(route, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request("http://127.0.0.1:11434/api/" + route, data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def ollama(raw, ids, repeats):
    # The server chooses placement and KV type. This tag has its own weights and projector.
    version = api("version")["version"]
    if not any(m["name"] == TAG for m in api("tags")["models"]):
        print(f"SKIP Ollama. {TAG} is not installed.")
        return
    print(f"Ollama {version}  {TAG}  auto placement", flush=True)
    options = dict(num_ctx=2048, num_batch=512, temperature=0, top_k=1, top_p=1, repeat_penalty=1,
                   seed=1, num_thread=8)

    def generate(prompt, count, keep):
        return api("generate", dict(model=TAG, raw=True, stream=False, prompt=prompt, keep_alive=keep,
                                    options=dict(options, num_predict=count)))

    trials = []
    for i in range(repeats):
        if api("ps")["models"]:
            print("SKIP Ollama. The service already has a model loaded.")
            return
        # A disjoint request alone does not evict cached prefixes. Release this runner after each trial.
        generate("List ten words starting with the letter A.\n1. Apple\n2.", 8, "90s")
        active = api("ps")["models"]
        if len(active) != 1 or active[0]["name"] != TAG or active[0].get("context_length") != 2048:
            raise SystemExit("Unexpected Ollama model or context length after warm-up")
        r = generate(raw, 129, 0)
        if (r["prompt_eval_count"] != 512 or r.get("prompt_eval_cached_count", 0) or r["eval_count"] != 129
                or (r.get("context") and r["context"][:512] != ids)):
            raise SystemExit("Ollama returned a cached, mismatched or incomplete trial")
        pp = 512e9 / r["prompt_eval_duration"]
        # Normalize to the 128 predictions after the first. Ollama's own rate uses eval_count (129).
        tg = 128e9 / r["eval_duration"]
        trials.append((pp, tg))
        print(f"run={i + 1} prefill={pp:.1f} tok/s decode={tg:.2f} tok/s "
              f"ollama_eval={129e9 / r['eval_duration']:.2f} tok/s VRAM={active[0]['size_vram'] / 2**20:.0f} MiB",
              flush=True)
        for _ in range(100):
            if not api("ps")["models"]:
                break
            time.sleep(.1)
    report("Ollama", trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "build/bin")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--kv", choices=("16",), default="16", help="FP16 cache for both engines")
    parser.add_argument("--fast", action="store_true", help="Also measure adaptive drafting on the same prompt")
    parser.add_argument("--skip-ollama", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("--repeats must be 1..100")
    # Apply the Instruct template once. Both raw text APIs receive the same bytes.
    raw = "<|im_start|>user\n" + PROMPT.read_text(encoding="utf-8") + "<|im_end|>\n<|im_start|>assistant\n"
    with tempfile.TemporaryDirectory(prefix="qvl-bench-") as tmp:
        path = Path(tmp) / "prompt.ids"
        command = [args.bin_dir / "qvl", "-m", MODEL, "--raw", "-p", raw, "--kv", args.kv,
                   "-c", "2048", "--batch", "512", "-n", "129", "--bench", str(args.repeats)]
        if args.fast:
            command.extend(["--reserve", "320"])
        native(command + ["--ids", path], args.repeats)
        if args.fast:
            native(command + ["--fast"], args.repeats, "qvl --fast")
        ids = list(map(int, path.read_text().split()))
        if len(ids) != 512:
            raise SystemExit(f"Expected 512 prompt IDs, got {len(ids)}")
        native([args.bin_dir / "qvl-llama-bench", MODEL, path, args.kv, str(args.repeats)], args.repeats)
    if not args.skip_ollama:
        try:
            ollama(raw, ids, args.repeats)
        except URLError as exc:
            raise SystemExit(f"Local Ollama request failed. {exc}") from exc


if __name__ == "__main__":
    main()
