# Local API

`flowllm serve` is the HTTP API the macOS app talks to. It binds **127.0.0.1 only**, on a port you pass or on a free port when you pass `0`. When the socket is bound it prints one JSON line on stdout and nothing else:

```json
{"port":53117,"version":"0.2.0"}
```

The version is `flowllm.__version__`. Uvicorn's log goes to stderr.

```bash
flowllm serve --no-banner --port 0 --token "$(openssl rand -hex 16)"
```

`--fake-engine` does not load a model and does not contact the Hugging Face hub. Token events and download progress from that mode are marked `"fake": true`. Speeds in that mode are null. It is for the app and for CI.

The process exits when stdin reaches EOF (the app should keep the pipe open) or when its parent pid changes. A terminal session is not treated as a closed pipe.

`import flowllm` does not import Starlette. The server is the optional extra `flowllm[app]` (`starlette`, `uvicorn`).

## Auth and bodies

Every `/v1` request must send `Authorization: Bearer <token>`. The token is compared as a sha256 digest, so the check does not short-circuit on the first differing character. A missing or wrong token is `401`:

```json
{"error":"unauthorized"}
```

Request bodies are JSON objects. Streams are Server-Sent Events: one JSON object per `data:` line, then a blank line. A line starting with `:` is a keep-alive and is not an event. A stream ends with `{"type":"done"}` or `{"type":"error","message":"..."}`.

Unknown fields on an event can be ignored. `phase` and `speed` on progress events, and `fake` on fake-engine events, are part of this API.

## GET /v1/health

```json
{"ok":true,"version":"0.2.0"}
```

## GET /v1/system

Live readings. A probe that does not exist is null. Backends that are not usable include `reason`. `detail` on `native` is the loaded GEMV backend (`python` means the compiled kernel fell back to PyTorch; the engine still runs).

```json
{
  "chip": "Apple M5",
  "memory_total_bytes": 17179869184,
  "memory_free_bytes": 6442450944,
  "swap_used_bytes": 0,
  "memory_pressure": "The system has 4294967296 (1048576 pages with a page size of 4096).\n\nSystem-wide memory free percentage: 40%",
  "thermal_state": {"source": "sysctl machdep.xcpm.cpu_thermal_level", "value": 0},
  "disk_free_bytes": 80000000000,
  "disk_path": "/Users/younes",
  "backends": [
    {"id": "native", "available": true, "reason": null, "detail": "python"},
    {"id": "mlx", "available": false, "reason": "MLX is not installed. On Apple Silicon it is the natural matmul backend; this build keeps the torch MPS path and leaves the hook empty."},
    {"id": "llama.cpp", "available": false, "reason": "llama-cpp-python is not installed. ..."}
  ]
}
```

The numbers above are the shape. A real response uses the machine's own readings. `thermal_state.value` is the integer sysctl returns, not a renamed enum. On Linux, `thermal_state` is `{"source":"sysfs","zones":[{"type":"...","millidegree_c":...}]}` or null. `memory_pressure` is the text of `memory_pressure` on macOS, or the PSI file on Linux.

There is no tokens-per-second field here.

## GET /v1/models

Local models plus the registry. This does not contact the hub.

`local` comes from the same scan as the terminal home screen (`find_models`), plus `~/FlowLLM/models`. `size_bytes` is the size on disk. `quant` is the prepared manifest's quant, or a quant token found in the filename (`Q4_K_M`, `4bit`, …). It is null when neither is present. `ref` is what you pass as `model` to `/v1/chat` (`mlx:owner/name`, a GGUF path, `ollama:name:tag`, a prepared directory, `image:<folder>`).

`registry[].download_size` is the string the terminal app already prints (`19.85 GB`, `about 0.4 GB`, `17.2 GB`, `27.6 GB`). It is not a byte count. `needs_download` is true when that file or snapshot is not already in the local cache or the model list.

```json
{
  "local": [
    {
      "name": "Qwen2.5-0.5B-Instruct-int4",
      "path": "/Users/younes/.cache/flowllm/Qwen2.5-0.5B-Instruct-int4",
      "ref": "/Users/younes/.cache/flowllm/Qwen2.5-0.5B-Instruct-int4",
      "kind": "flowllm",
      "size_bytes": 420000000,
      "quant": "int4",
      "backend": "native",
      "backend_available": true,
      "backend_reason": null
    }
  ],
  "registry": [
    {
      "id": "bartowski/Qwen2.5-32B-Instruct-GGUF/Qwen2.5-32B-Instruct-Q4_K_M.gguf",
      "kind": "gguf",
      "download_size": "19.85 GB",
      "needs_download": true
    }
  ]
}
```

## GET /v1/models/resolve?id=

Call this **before** asking the user to confirm a download. It reads Hugging Face file metadata (the listing, not the weights) and returns the byte total and the file list. It does not download.

`id` is:

- a registry id, such as `bartowski/Qwen2.5-32B-Instruct-GGUF/Qwen2.5-32B-Instruct-Q4_K_M.gguf` or `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` or `ollama:qwen2.5:7b`
- any Hugging Face repo id, `owner/name` (the whole repo)
- `owner/name/path/to/file` (that one file)
- the `mlx:` prefix the model list uses; it is stripped

`download_bytes` is the sum of the hub's file sizes. If any file has no size, `download_bytes` and `remaining_bytes` are null. `cached_bytes` counts a finished cache file, or the `.incomplete` blob the hub will resume. `remaining_bytes` is what is still missing. `documented_size` is the registry string when the id is one of ours, otherwise null. The confirmation sheet should show `download_bytes` when `source` is `"hub"`. Do not add it to `documented_size`.

`prepare_supported` is true only when the listing contains `config.json` and a `.safetensors` file. A GGUF file and an Ollama tag are false, with `prepare_reason`.

An unknown repo is `404`. A hub failure is `502`. A malformed id is `400`.

```json
{
  "id": "org/name",
  "repo": "org/name",
  "file": null,
  "kind": "snapshot",
  "source": "hub",
  "download_bytes": 1000,
  "cached_bytes": 400,
  "remaining_bytes": 600,
  "files": [
    {"path": "config.json", "bytes": 100, "cached_bytes": 100, "complete": true},
    {"path": "model.safetensors", "bytes": 900, "cached_bytes": 300, "complete": false}
  ],
  "prepare_supported": true,
  "prepare_reason": null,
  "documented_size": null,
  "needs_download": true,
  "fake": false
}
```

Ollama ids are not on the hub. `source` is `"registry"`, `download_bytes` is null, `files` is empty, and `documented_size` is the string from the registry (`about 4.7 GB` and the like).

With `--fake-engine`, `source` is `"fake"` and the hub is not called. A checkpoint-shaped id gets a stand-in of **1152 bytes** (`config.json` 128, `model.safetensors` 1024). That number is the fixture, not a model. A GGUF or Ollama id still has `download_bytes: null` and the registry string. Every fake payload has `"fake": true`.

## POST /v1/models/download

```json
{"id":"org/name","confirmed":true,"prepare":false,"quant":"int4"}
```

`confirmed` must be the JSON boolean `true`. `false`, `"true"`, and `1` are refused with `400` and no job is created:

```json
{
  "error": "download refused until confirmed is true",
  "id": "org/name",
  "documented_size": null,
  "resolve": "/v1/models/resolve"
}
```

Show the resolve response, wait for the user, then send `confirmed: true`.

`prepare: true` runs `flowllm.prepare_layers` on the snapshot after the download, into `~/FlowLLM/models/<repo>[-int4|int8]`. `quant` is `int4`, `int8`, or omitted (stored float16). A GGUF or any id with `prepare_supported: false` is `400` and nothing is downloaded. `prepare_layers` writes one shard at a time and resumes its own journal if you run it again.

The response is `202`:

```json
{"id":"<job id>","kind":"download","status":"queued"}
```

Read `GET /v1/jobs/<id>/events`. Download progress:

```json
{"type":"progress","phase":"download","fraction":0.4,"label":"model.safetensors","bytes_done":400,"bytes_total":1000,"speed":250.0}
```

`bytes_done` / `bytes_total` are bytes. `fraction` is `bytes_done / bytes_total`, or null when the total is unknown. `speed` is bytes per second **received in this run**. Bytes already in the cache are not counted as speed. `speed` is null until both the new-byte count and the elapsed time are non-zero. `label` is the file currently moving.

The hub cache is resumed, not restarted: the call passes `force_download: false` and does not pass the deprecated `resume_download` flag. The hub continues an `.incomplete` blob on its own. That blob is kept when you cancel, and the next download of the same id continues it. hf_transfer and Xet are off for the duration, because they do not report bytes until a file ends.

Cancel is `POST /v1/jobs/<id>/cancel`. The worker process group is killed. The stream then ends with:

```json
{"type":"error","message":"cancelled"}
```

Prepare progress, after the files are on disk:

```json
{"type":"progress","phase":"prepare","fraction":0.5,"label":"layer_000","bytes_done":null,"bytes_total":null,"speed":null}
```

A log line is `{"type":"log","line":"..."}`. The result copies the hub total and, when prepare ran, the `PrepareReport` fields from that run (`elapsed_s`, `weight_bytes`, `shards_written`, …). It does not invent a speed.

```json
{"type":"result","id":"org/name","repo":"org/name","path":"/Users/younes/.cache/huggingface/hub/...","download_bytes":1000,"fake":false,"prepare":{"path":"/Users/younes/FlowLLM/models/org-name-int4","quant":"int4","layers":24,"elapsed_s":12.0,"weight_bytes":500,"directory_bytes":520,"source_bytes":1000,"peak_rss_bytes":800,"max_held_bytes":40,"shards_written":20,"shards_skipped":4,"shards_rewritten":0,"fake":false}}
```

```json
{"type":"done"}
```

Ollama registry ids run `ollama pull`. Those logs are text. `download_bytes` stays null; the output is not parsed into a byte count.

## POST /v1/models/prepare

```json
{"id":"org/name","path":"/path/to/checkpoint","quant":"int4"}
```

One of `id` or `path`. This calls `flowllm.prepare_layers`. A local directory does not need `confirmed`. A repo id can download, so it is refused with `400` unless `confirmed` is true. Prefer download with `prepare: true`, which has the byte total from resolve. Output goes to `~/FlowLLM/models`. A directory that already has `flowllm.json` is returned as `already_prepared` and not rewritten.

`202` then the job stream. `may_download` is not set on a local prepare.

## POST /v1/chat

```json
{"model":"mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit","messages":[{"role":"user","content":"Hello"}],"max_tokens":256,"temperature":0.7,"backend":"auto","chat_id":"optional"}
```

`model` is a `ref` from `/v1/models`, or any id `open_engine` already accepts. `backend` is `auto` (the default), `mlx`, `llama.cpp`, or `native`. Omitted `max_tokens` is 256, `temperature` is 0.7, `top_p` is 0.9, matching `flowllm chat`. The response header `X-Chat-Id` is the id, and every event repeats `chat_id`.

One model is loaded at a time. A second chat while the first is running is `409` `{"error":"a model is already in use"}`.

Events:

```json
{"type":"phase","name":"loading","progress":0.0,"chat_id":"..."}
{"type":"phase","name":"prefill","progress":null,"chat_id":"..."}
{"type":"token","text":"Hello","chat_id":"..."}
{"type":"phase","name":"decode","progress":null,"chat_id":"..."}
{"type":"stats","tok_per_s":16.1,"backend":"mlx","layers_resident":64,"layers_streamed":0,"prefetch_hit_rate":0.42,"memory_free":5000000000,"fake":false,"chat_id":"..."}
{"type":"done","chat_id":"..."}
```

`phase.name` is `loading`, `prefill`, or `decode`. `progress` is null when the engine does not report a fraction. `stats.tok_per_s` is the engine's own counter: MLX `session.last["tokens_per_second"]`, or llama.cpp `perf()` (null when a draft model is on, because that counter over-counts). The torch streaming path does not return a rate, so `tok_per_s` is null there rather than a clock measured in the server. `layers_resident` and `layers_streamed` come from the plan the engine already built. `prefetch_hit_rate` is the MLX expert-cache hit rate when that engine reports one, otherwise null. `memory_free` is `psutil`'s available bytes at the end of the turn.

The fake engine's text is the characters of `fake: ` plus the last user message, cut to `max_tokens`. Stats are `backend: "fake"`, `tok_per_s: null`, `layers_resident: 0`, `layers_streamed: 0`, `fake: true`. `memory_free` is still the machine's available memory.

`POST /v1/chat/cancel` with `{"chat_id":"..."}` sets the cancel flag. MLX stops between pieces. Torch and llama.cpp stop at the next piece they yield; closing them from the cancel thread is not safe. Unknown id is `404`.

A memory guard watches the turn. If swap grows by the same limit the self-test uses, or memory pressure hits critical, the stream ends with `{"type":"error","message":"stopped to protect the Mac: ..."}`.

`/v1/chat` does not write the chats folder. Save the transcript with `/v1/chats`.

## /v1/chats

Files in `~/Library/Application Support/FlowLLM/chats/<id>.json` (override with `FLOWLLM_CHATS_DIR`).

`GET /v1/chats` returns `{"chats":[...]}` sorted by `updated` descending.

`POST /v1/chats` creates one. Title defaults to the first user message, trimmed to 80 characters, or `New chat`.

```json
{"id":"...","title":"Hello","model":"mlx:org/name","messages":[{"role":"user","content":"Hello"}],"created":"2026-11-17T03:00:00+00:00","updated":"2026-11-17T03:00:00+00:00"}
```

`GET`, `PATCH`, and `DELETE /v1/chats/<id>`. PATCH replaces the fields you send (`title`, `model`, `messages`) and refreshes `updated`. DELETE returns `{"ok":true,"id":"..."}`. Unknown id is `404`.

## POST /v1/selftest, /v1/tune, /v1/bench, /v1/images

Each returns `202` and a job. These call the same functions as the terminal commands (`run_suite`, MLX or torch `tune`, `run_benchmark`, `images.command`). **They can download weights.** The `202` body includes `"may_download": true` on selftest, tune, and bench. The app should not start them until the user has agreed. The download endpoint is the one that refuses without `confirmed`.

```json
{"mode":"quick"}
{"mode":"decode"}
{"mode":"big","size":"14b"}
```

`mode` is `quick`, `decode`, or `big`. `decode` is `flowllm selftest --decode` (on a Mac without an Apple GPU the suite returns `b4_status: "skip"` and does not invent a rate). `big` defaults to `14b`; `size` may be `14b`, `32b`, or `moe`. Reports are written under `~/FlowLLM/results`.

```json
{"model":"mlx:mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"}
{"model":"Qwen/Qwen2.5-0.5B-Instruct","tokens":16}
{"prompt":"a red fox","steps":20,"size":"1024x1024","model":"mflux-community/qwen-image-2512-mflux-q4"}
```

`size` for an image is a number (square), `"WxH"`, or `{"width":1024,"height":1024}`. Omitted size is 1024, omitted steps is 20, seed is 42, reserve is 6 GB: the defaults of `flowllm image`. The picture is written to `~/FlowLLM/results/images/`. The job result's `result` object is the JSON line `image_stream.py` printed, unchanged.

With `--fake-engine` these jobs emit a log line and `{"type":"result","fake":true,"kind":"..."}` and do not run.

## GET /v1/jobs/{id}/events and POST /v1/jobs/{id}/cancel

The event stream replays what already happened, then follows until `done` or `error`. Cancel returns `{"id":"...","status":"cancelled"}` and the stream ends with `{"type":"error","message":"cancelled"}`. Unknown job is `404`.

Progress, as sent by a download (see above) or by any job that has a fraction:

```json
{"type":"progress","fraction":0.25,"label":"model.safetensors","bytes_done":250,"bytes_total":1000,"speed":100.0,"phase":"download"}
{"type":"log","line":"hub reports 1000 bytes, 400 already in the cache; the download resumes"}
{"type":"result","path":"/tmp/model"}
{"type":"done"}
{"type":"error","message":"cancelled"}
```

`bytes_done`, `bytes_total`, `fraction`, and `speed` are null when that job has no byte counter. They are never filled in with a guess.

## GET /v1/reports

Reads `results.json` and `benchmark_*.json` under `~/FlowLLM/results` and under `~/flowllm-results` (where `flowllm selftest` still writes unless `--dest` is set). `FLOWLLM_RESULTS` is added when set.

`numbers` is the parsed file. Dates and models that the file does not contain are null. Nothing is averaged or rounded.

```json
{
  "reports": [
    {
      "id": "results/mac-20261112-010203/results.json",
      "date": "2026-11-12T01:02:03+00:00",
      "model": "Qwen/Qwen2.5-0.5B-Instruct",
      "path": "/Users/younes/FlowLLM/results/mac-20261112-010203/results.json",
      "numbers": {"started": "2026-11-12T01:02:03+00:00", "model": "Qwen/Qwen2.5-0.5B-Instruct", "steps": []}
    }
  ]
}
```

## What the server will not do

- Bind anything except 127.0.0.1.
- Download, or prepare a remote repo, unless `confirmed` is true.
- Turn a registry phrase such as `about 0.4 GB` into a byte count.
- Report a tokens-per-second the engine did not record.
- Load more than one model at a time.
