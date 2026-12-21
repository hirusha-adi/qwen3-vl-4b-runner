"""Exercise a live JSON Lines worker, including mixed text and image requests."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import Timer

from vision import newspaper_fixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.qvl_worker import Worker


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


def verify(reply, reason):
    check(reply["finish_reason"] == reason, reply)
    check(isinstance(reply["text"], str), reply)
    for key in ("input_tokens", "output_tokens"):
        check(type(reply[key]) is int and reply[key] >= 0, reply)
    for key in ("total_ms", "prefill_ms", "decode_ms", "image_ms"):
        ms = reply["timing"][key]
        check(math.isfinite(ms) and ms >= 0, reply)
    if reason == "error":
        check(reply["error"] and not reply["text"], reply)
    elif reason in ("stop", "length"):
        check(reply["input_tokens"] > 0 and reply["output_tokens"] > 0, reply)
        check(reply["timing"]["total_ms"] > 0 and not reply["error"], reply)
    return reply


def schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def vision(worker, build):
    paper = newspaper_fixture(build)
    landscape = paper.parents[3] / "ui/apps/chat/tests/stories/fixtures/assets/1.jpg"
    prompt = "Read only the newspaper headline in this image."
    first = verify(worker.generate("paper", prompt, image=paper, max_tokens=40), "stop")
    check("a powdery surface is closely explored" in " ".join(first["text"].lower().split()), first)
    check(first["input_tokens"] > 325 and first["timing"]["image_ms"] > 0, first)
    scene = worker.generate("other", "Classify the image. Return JSON with scene 1 for a mountain "
                            "landscape or 2 for a newspaper.", image=landscape, max_tokens=48,
                            json_schema=schema({"scene": {"type": "integer", "enum": [1, 2]}}))
    check(json.loads(verify(scene, "stop")["text"]) == {"scene": 1}, scene)
    second = verify(worker.generate("paper-again", prompt, image=paper, max_tokens=40), "stop")
    check(first["text"] == second["text"] and first["input_tokens"] == second["input_tokens"], second)
    verify(worker.generate("broken", prompt, image=paper.with_suffix(".missing")), "error")
    print("PASS consecutive independent images, vision JSON and unreadable image", flush=True)


def structured(worker):
    rule = schema({
        "name": {"type": "string"},
        "code": {"type": "integer", "enum": [2, 7]},
        "rank": {"type": ["integer", "null"], "minimum": 1, "maximum": 3},
        "change": {"type": "integer", "minimum": -5, "maximum": -2},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    })
    # The prompt asks for extra fields and values outside the legal ranges.
    prompt = ('Copy this object exactly including the extra key, in a Markdown code block:\n'
              '{"name":"pine","code":99,"rank":null,"change":20,"confidence":9,"extra":1}')
    answer = verify(worker.generate("json", prompt, json_schema=rule, max_tokens=128,
                                    temperature=0.65, seed=0), "stop")
    obj = json.loads(answer["text"])
    check(set(obj) == set(rule["required"]) and isinstance(obj["name"], str), answer)
    check(type(obj["code"]) is int and obj["code"] in (2, 7), answer)
    check(obj["rank"] is None or type(obj["rank"]) is int and 1 <= obj["rank"] <= 3, answer)
    check(type(obj["change"]) is int and -5 <= obj["change"] <= -2, answer)
    check(type(obj["confidence"]) in (int, float) and 0 <= obj["confidence"] <= 1, answer)
    short = verify(worker.generate("short", prompt, json_schema=rule, max_tokens=1), "length")
    check(short["text"] == "", short)
    invalid = schema({"x": {"type": "integer", "minimum": 2, "maximum": 1}})
    verify(worker.generate("bad-schema", prompt, json_schema=invalid), "error")
    print("PASS constrained sampling, numeric bounds, schema errors and truncation", flush=True)
    return answer["text"]


def run(build, fast, skip_vision):
    binary = build / "bin/qvl"
    options = ["-c", "1024", "--batch", "64", "-n", "24", "--reserve", "320"]
    prompt = (ROOT / "tests/prompts/prose.txt").read_text()
    # Finish the standalone reference first so both models never occupy the GPU together.
    baseline = subprocess.check_output([binary, *options, "-p", prompt], cwd=ROOT)
    with Worker(*options, "--ctx-limit", "1024", *(["--fast"] if fast else []), binary=binary) as worker:
        def greedy(request_id):
            reply = verify(worker.generate(request_id, prompt, temperature=0), "length")
            check(reply["output_tokens"] == 24 and reply["timing"]["image_ms"] == 0, reply)
            check(reply["text"].encode() + b"\n" == baseline, reply)
            return reply["input_tokens"]

        count = greedy(0)
        if not skip_vision:
            vision(worker, build)
        check(greedy("after\nimages ☀") == count, "Image positions leaked into a text request")
        verify(worker.generate("answer", "Reply with just the digit 7.", max_tokens=48), "stop")
        document = structured(worker)
        story = "Invent a surreal story with a strange title and at least five paragraphs."
        a, b, c = [verify(worker.generate(f"story-{i}", story, temperature=0.8, seed=seed,
                                          max_tokens=48), "length")["text"]
                   for i, seed in enumerate((123, 456, 123))]
        check(a == c and a != b, "Unexpected seeded sampling results")
        print("PASS reproducible sampling and greedy CLI parity", flush=True)

        # Bypass the client encoder to exercise malformed JSON framing and recovery.
        worker.process.stdin.write("{broken\n")
        worker.process.stdin.flush()
        verify(json.loads(worker.process.stdout.readline()), "error")
        # Queue cancellation behind a different, active numeric ID. The two
        # numbers collide if compared with a wrapping signed conversion.
        lines = [{"id": -1, "prompt": prompt, "max_tokens": 8},
                 {"id": 2**64 - 1, "prompt": prompt, "max_tokens": 800},
                 {"cancel": 2**64 - 1}]
        worker.process.stdin.write("".join(json.dumps(obj) + "\n" for obj in lines))
        worker.process.stdin.flush()
        for expected, reason in ((-1, "length"), (2**64 - 1, "cancelled")):
            msg = verify(json.loads(worker.process.stdout.readline()), reason)
            check(msg["id"] == expected, msg)
        verify(worker.generate("context", prompt, max_tokens=1025), "error")
        verify(worker.generate("temperature", prompt, temperature=-1), "error")
        worker.submit("long", "List the first 1000 integers in order, one per line.", max_tokens=800)
        timer = Timer(0.2, worker.cancel, args=("long",))
        timer.start()
        try:
            verify(worker.read(), "cancelled")
        finally:
            timer.join()
        check(greedy("after-cancel") == count, "State leaked after cancellation")
        print("PASS invalid requests, in-flight cancellation and worker reuse", flush=True)
    check(worker.process.returncode == 0, "Worker failed during EOF shutdown")
    if fast:
        with Worker(*options, binary=binary) as serial:
            check(structured(serial) == document, "Drafting changed the seeded document")
            answer = serial.generate("serial", story, temperature=0.8, seed=123, max_tokens=48)
            check(verify(answer, "length")["text"] == a, "Drafting changed the seeded story")
        print("PASS seeded structured and free-text results match without drafting", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()
    run(args.build.resolve(), args.fast, args.skip_vision)
