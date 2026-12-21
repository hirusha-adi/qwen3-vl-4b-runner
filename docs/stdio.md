# Running qvl from Python

Start one worker per loaded model. It processes one request at a time. You can alternate text and images in any order with or without `--fast`. Every request is a new user message. Send any background information needed for the answer in that request.

## Python example

Follow the [build and download instructions](../README.md#download). Run this from the repository root with a local `photo.jpg`. The [client](../tools/qvl_worker.py) uses the Python standard library. Remove `"--fast"` if you did not install the EAGLE-3 helper.

```python
import json
from tools.qvl_worker import Worker

schema = {
    "type": "object",
    "properties": {
        "caption": {"type": "string", "maxLength": 120},
        "scene": {"type": "integer", "enum": [1, 2, 3]},
        "people": {"type": ["integer", "null"], "minimum": 0, "maximum": 100},
    },
    "required": ["caption", "scene", "people"],
    "additionalProperties": False,
}

with Worker("--fast", "-c", "2048") as worker:
    story = worker.generate("a", "Write a two-sentence ghost story.",
                            temperature=0.75, seed=42, max_tokens=96)
    print(story["finish_reason"], story["error"] or story["text"])

    result = worker.generate(
        "b",
        "Describe the photo. Use scene 1 for indoors, 2 for outdoors, "
        "or 3 for unclear. Count visible people or use null if uncertain.",
        image="photo.jpg", json_schema=schema, max_tokens=160,
    )
    if result["finish_reason"] == "stop":
        print(json.loads(result["text"]))
    else:
        print(result["finish_reason"], result["error"])
    print(result["input_tokens"], result["output_tokens"], result["timing"])
```

`Worker` adds `--stdio`, starts qvl in the repository root and resolves image paths against the Python caller's working directory. Pass `binary="/path/to/qvl"` for another build. Keep the context manager open across calls. The client permits one outstanding request. Request errors arrive as dictionaries. Process, pipe and protocol failures raise exceptions.

## Wire format

Start `./build/bin/qvl --stdio --fast -c 2048 -n 128` from the repository root. Write one UTF-8 JSON object per line to stdin and flush after each line. Escape newlines inside strings. Read one complete line from stdout for each inference request. qvl flushes replies in input order. Diagnostics, including startup and vision placement, go to stderr. Inherit stderr or drain it separately. There is no startup message on stdout. Closing stdin drains pending requests and exits.

```jsonl
{"id":1,"prompt":"Return the digit 8","max_tokens":25}
{"id":"photo","prompt":"What is the headline?","image":"paper.png","max_tokens":64}
{"id":"rating","prompt":"Rate the clarity of this sentence from 1 to 3.","json_schema":{"type":"object","properties":{"score":{"type":"integer","enum":[1,2,3]}},"required":["score"],"additionalProperties":false}}
```

| Request field | Meaning |
|---|---|
| `id` | Required string or integer from −2⁶³ through 2⁶⁴−1. Use a unique ID for each outstanding request. |
| `prompt` | Required nonempty string. qvl applies the Instruct template. |
| `image` | Optional nonempty local file path for one still image. Relative paths use qvl's working directory. Omit for text. |
| `max_tokens` | Output limit from 1 to 262144. Defaults to `-n` or 128. |
| `temperature` | Number from 0 to 2. Zero, the default, is greedy. Try 0.65 to 0.8 for creative text. |
| `seed` | Optional integer from 0 through 2⁶⁴−1. Positive temperature uses a fresh per-request generator. Zero temperature ignores the seed. |
| `json_schema` | Optional object describing the output as detailed below. |

Omit unused fields. Unknown fields, invalid types and malformed input return errors. A malformed line or invalid ID gives `id: null`. A startup failure such as an unreadable language model exits with a diagnostic on stderr. A missing projector affects image requests only.

### Context growth and output limits

The worker initially reserves 1,024 KV rows with `--fast` and 2,048 otherwise. `-c` sets the starting size. If a request needs more space, qvl grows the cache before processing the prompt. It uses available GPU memory first, then stages FP16 cache layers from system RAM. This also works with image requests. The language model remains loaded.

```python
from tools.qvl_worker import Worker

with Worker("--fast", "-c", "1024", "--ctx-limit", "4096") as worker:
    result = worker.generate("long", "Write a detailed beginner's guide to tides.",
                             max_tokens=1536)
    print(result["finish_reason"], result["output_tokens"])
```

- The number of rows required for a request is `input_tokens + max_tokens - 1`. It includes the full output budget even if the model stops early. Visual rows, template markers and schema instructions count towards the input.
- `--ctx-limit` sets a hard ceiling up to 262,144 rows, the default maximum. To keep the previous fixed-capacity behavior, set `-c` and `--ctx-limit` to the same value. A request beyond the ceiling or available memory returns `error`. Prompts are never truncated to fit.
- `max_tokens` is still an explicit output limit. A `length` reply means that the generation budget ran out. Increase `max_tokens` if you want a longer answer. Structured text stays empty on `length`.
- With `--kv-offload`, the target cache can grow using system RAM and existing GPU allocations. Under heavy pressure `--fast` can also move its helper to RAM and use that GPU space for the cache. This can help leave VRAM for other applications. The default automatic placement is usually faster. Check stderr for `KV growth`, the number of GPU layers and the amount of RAM in use. See [overflow measurements](overflow.md) for the tested range.

Use `-m`, `--mmproj`, `--eagle`, `--draft`, `--batch`, `--reserve` and `--no-graph` at startup as needed. Send prompts and images through the protocol. One-shot prompt, raw completion, benchmark and token or logits export flags are incompatible with `--stdio`.

## Responses

One example reply to the first line above, with rounded timings, is shown below.

```json
{"id":1,"text":"8","finish_reason":"stop","input_tokens":13,"output_tokens":1,"timing":{"total_ms":74.08,"image_ms":0,"prefill_ms":61.58,"decode_ms":12.0},"error":null}
```

| `finish_reason` | What to do |
|---|---|
| `stop` | The model reached an end token or the schema object closed. Use `text` directly for plain text. With a schema, parse `text` once with `json.loads`. |
| `length` | The output limit was reached. Plain text contains the generated prefix. For a schema, `text` is empty. Retry with a larger budget if needed. |
| `cancelled` | The request was cancelled. `text` is empty. The worker can accept another request. |
| `error` | Read the diagnostic string in `error`. `text` is empty. Fix the request before retrying. |

The `id` echoes the request. The `error` field is null except on errors. `input_tokens` counts the full prompt including template markers, schema instructions and visual rows. `output_tokens` counts generated tokens, excluding end markers and rejected proposals. Counts reflect work done so far even if partial text is withheld. A plain-text limit that bisects a UTF-8 character can produce a replacement character.

All `timing` values are milliseconds. `total_ms` runs from dequeue through response preparation, excluding startup, queue time and writing to the pipe. `image_ms` includes image preparation and encoding plus any lazy projector load. `prefill_ms` includes processing the input and selecting the first token. `decode_ms` covers subsequent steps. Skipped stages have zero duration. Validation and tokenization also contribute to the total.

## Constrained JSON

For a successful structured reply, `text` contains one compact JSON object with no Markdown fences or prose. The decoder checks token candidates against the schema and stops on a complete object, even if the closing brace uses the last allowed token. Only parse structured text on `stop`. Incomplete documents are withheld. Constraints control form and allowed values. The application still needs to assess factual accuracy.

- Use `type: object` with `properties` and an optional list of `required` property names. The decoder emits declared keys at most once in declaration order and can omit optional keys. It never adds other keys, including when `additionalProperties` is omitted or true. Use `additionalProperties: false` to express that requirement explicitly.
- Supported properties are `string`, `integer`, `number`, `boolean` and `null`. Strings support `minLength` and `maxLength` in Unicode code points. Use `enum` for integer, string or boolean choices.
- Use `["integer","null"]` as a type for a nullable integer. When combined with `enum`, include null in the enum if desired. An `anyOf` with one scalar schema and `{"type":"null"}` also works.
- Numeric fields support `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`. Integers are signed 64-bit. Decimal output stays within the same range with up to 18 fractional digits. The request parser reads floating-point bounds as doubles.
- Annotations such as `title`, `description`, `examples` and `default` can guide the model. Defaults are never inserted automatically. Unsupported constraints such as nested objects, arrays, references and patterns produce a request error.

## Cancellation

While a request is running, send a separate line on the same stdin and flush it.

```json
{"cancel":"photo"}
```

This targets the first active or queued request with that ID. The original request gets a single reply. There is no separate cancellation acknowledgement. Unknown IDs and cancellations arriving after completion are ignored. Cancellation is cooperative during projector loading, CPU vision layers, prompt chunks and decode steps. Running GPU work and image preprocessing can delay the reply.

From Python, another thread can call `worker.cancel(request_id)` during `generate`. Alternatively, split submission and reading. Always read the pending reply, even when completion races with cancellation.

```python
from tools.qvl_worker import Worker

with Worker() as worker:
    worker.submit("long", "List the first 1000 integers.", max_tokens=1000)
    worker.cancel("long")
    print(worker.read()["finish_reason"])
    print(worker.generate("next", "What is 6 times 7?")["text"])
```

## Measuring throughput

Run `python3 tools/benchmark_worker.py --only worker --repeats 3 > /tmp/qvl.csv` and then `python3 tools/benchmark_worker.py --report /tmp/qvl.csv`. This requires the model, helper and image projector. See [measured speeds and methodology](worker-performance.md) for the CLI comparison, the impact of available GPU memory and examples with a smaller context.

## Checks

```sh
ctest --test-dir build --output-on-failure
python3 tests/stdio.py
python3 tests/stdio.py --fast
python3 tests/overflow.py --fast
```

The [live tests](../tests/stdio.py) use the pinned llama.cpp image fixtures and the downloaded weights. They check text before and after different images, repeated OCR, structured image classification, seeded output, token limits, invalid input, cancellation and recovery. Use `--skip-vision` without the projector or `--build build-clean` for a different build. The [schema unit tests](../tests/test_schema.cpp) run without loading model weights.
