"""Synchronous, standard-library client for one persistent qvl process.

    with Worker("--fast", "-c", "2048") as worker:
        result = worker.generate("question", "What is a fjord?")
        print(result["text"])

Use one request at a time. Another thread may call cancel() during generate().
Worker errors are returned as responses. Process and transport failures raise.
"""

import json
from pathlib import Path
import subprocess
from threading import Lock


ROOT = Path(__file__).resolve().parents[1]


class Worker:
    def __init__(self, *args, binary=ROOT / "build/bin/qvl", stderr=None):
        self._lock = Lock()
        self._active = None
        # Inherit diagnostics by default. A log file can capture placement and load times.
        self.process = subprocess.Popen(
            [Path(binary).resolve(), "--stdio", *args], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, encoding="utf-8", bufsize=1,
        )

    def _send(self, message):
        line = json.dumps(message, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def submit(self, request_id, prompt, *, image=None, max_tokens=None, temperature=None,
               seed=None, json_schema=None):
        """Begin a generation. Call read() to collect its single response."""
        if type(request_id) not in (str, int):
            raise TypeError("request_id must be an integer or a string")
        if isinstance(request_id, int) and not -(1 << 63) <= request_id < (1 << 64):
            raise ValueError("request_id exceeds the 64-bit integer range")
        request = {"id": request_id, "prompt": prompt}
        if image is not None:
            request["image"] = str(Path(image).resolve())
        for name, value in (("max_tokens", max_tokens), ("temperature", temperature),
                            ("seed", seed), ("json_schema", json_schema)):
            if value is not None:
                request[name] = value
        with self._lock:
            if self._active is not None:
                raise RuntimeError("Read the pending response before submitting another request")
            self._send(request)
            self._active = request_id

    def cancel(self, request_id):
        """Ask qvl to cancel the active request. Its response still needs to be read."""
        with self._lock:
            if type(request_id) in (str, int) and request_id == self._active:
                self._send({"cancel": request_id})

    def read(self):
        """Wait for the submitted request. Use a single reader per worker."""
        with self._lock:
            expected = self._active
            if expected is None:
                raise RuntimeError("No pending request")
        # A cancellation must be able to reach stdin while this read is blocking.
        line = self.process.stdout.readline()
        if not line:
            raise EOFError(f"qvl closed stdout while processing request {expected!r}")
        result = json.loads(line)
        actual = result.get("id") if isinstance(result, dict) else None
        if type(actual) is not type(expected) or actual != expected:
            raise RuntimeError(f"Unexpected qvl response for {expected!r}: {result!r}")
        with self._lock:
            self._active = None
        return result

    def generate(self, request_id, prompt, **options):
        self.submit(request_id, prompt, **options)
        return self.read()

    def close(self):
        """Release the model, including when the caller exits with a pending request."""
        if self.process.stdin.closed:
            return
        try:
            if self._active is not None:
                self.cancel(self._active)
            self.process.communicate(timeout=10)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.communicate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
