# Architecture overview

Project YT runs as a single-process local studio on Android/Termux. A FastAPI
server owns the HTTP API and the browser UI. One worker thread per project runs
the production pipeline. The source tree never stores runtime state or secrets.

## Layers and owners

| Layer | Path | Responsibility |
| --- | --- | --- |
| Entry points | `server/main.py`, `launcher/yt` | Start the local server, install or diagnose the environment. |
| HTTP API | `ytv2/server.py` | Project routes, settings, provider tests, review decisions, SSE events, static UI and PWA assets. |
| Public runtime | `ytv2/config.py` | Runtime home (`PROJECT_YT_HOME`, default `~/.project-yt`), config.json, secrets.json, project directories. |
| Pipeline | `ytv2/pipeline.py` | Plan, transcribe, search, download, review gate, timeline, render, repair, export. |
| Search | `ytv2/retrieval.py`, `retrieval_learning.py`, `media_apis.py` | Bounded queries, cache, ranking, provider health, candidate selection. |
| Production helpers | `app/pipeline/` | Render graph, chunk drafts, merge, captions, audio mix, validation. |
| Service adapters | `app/llm/`, `app/transcription/`, `app/media/`, `app/mcp/` | LLM providers, Parakeet CTC ASR, FFmpeg wrappers, provider registry. |
| Storage and compatibility | `app/storage.py`, `app/config.py`, `app/version.py` | Cache maintenance, legacy config alias, release version. |
| UI | `server/static/index.html`, `assets/` | Single-page studio, service worker, manifest, icons, bundled font. |
| Android shell | `android/` | WebView wrapper for `http://127.0.0.1:8642` with a Termux setup screen. |

`ytv2/` is the production pipeline and API. `app/pipeline/` holds helpers that
the production pipeline imports. Older helper modules under `app/` remain for
compatibility and must not start a second server or pipeline.

## Request flow

1. The UI uploads narration to `POST /api/projects`. The server saves the file
   under the project work directory, writes the manifest, and starts one worker.
2. The pipeline plans chapters and required visual, SFX, and music slots. It
   requests one global production plan with bounded work units.
3. Cloud transcription returns word timestamps through the Parakeet adapter.
4. Search runs bounded parallel queries. Each candidate is normalized, ranked,
   filtered for relevance and technical limits, downloaded, and verified.
5. The download review gate pauses at `awaiting_review`. `proceed` is accepted
   only when every planned visual, SFX, and music item is downloaded and
   verified. `retry` reuses verified downloads and searches only missing slots.
6. Timeline, chunk draft render, merge, audio mix, captions, and final checks
   produce the video and report. Checkpoints let a crashed worker resume.
7. The UI polls project state and receives progress through SSE. On a stream
   error it reconnects and resyncs project state, activity, and logs.

## Runtime state

`PROJECT_YT_HOME` selects the runtime home. If it is not set, state goes to
`~/.project-yt`. The source checkout is separate from runtime state.

- `config.json` holds providers, settings, and source options.
- `secrets.json` holds API keys with owner-only permissions where supported.
  A corrupt secrets file is never overwritten by a read; writes report an error.
- `projects/<id>/` holds the manifest, logs, assets, work files, checkpoints,
  final video, and report. Project ids are validated before path use.
- `cache/` holds retrieval and media cache entries. Cleanup skips reusable
  learning and provider-health files.

## Invariants

- Project ids, file paths, and download names are validated or sanitized before
  use. Work and cleanup paths must stay inside the project work directory.
- Provider priority is an integer and `enabled` is a boolean. Model discovery
  accepts only `http` or `https` URLs and bounds the response size.
- All FFmpeg subprocess errors and timeouts become `RuntimeError` with context.
  Probes are cached. Rendering uses a uniform codec profile so chunks concat.
- Parallel drafts copy the chunk before render. In-place camera-state changes
  stay inside one attempt.
- Chain cache writes are atomic and validated before reuse. Caption files are
  per chunk. Failed split encodes remove their part files.
- The service worker never caches `/api/`, SSE, `/sw.js`, or Range requests.
  Shell files are network-first with a cached offline fallback.
- The Android shell loads only the local server in the WebView. Cleartext HTTP
  is allowed only for `127.0.0.1` and `localhost`. External links open in the
  system browser. File and content URL access are disabled.
- `app/version.py` is the single release version. `APP_VERSION` in
  `ytv2/server.py` names the deterministic API contract. `/api/health` reports
  both `release` and `build`.

## Versioning and release

`app/version.py`, `android/README.md`, and the APK file name must change
together. The Android release APK is signed with the private keystore kept
outside git. Keep the same keystore for every update so phones can upgrade in
place. The APK is a shell: Python, FFmpeg, and models run in Termux.

## Split roadmap

The production pipeline is one large module. Future work should extract it in
small, test-covered steps without changing behavior:

1. Asset acquisition and review gate module (search, download, verify, review).
2. Timeline and render module (plan to events, chunks, merge, export).
3. Recovery and repair module (checkpoints, retries, health, final checks).
4. Keep `ytv2/pipeline.py` as a thin facade and keep existing imports stable.
5. After each split, run the focused pipeline and integration tests before the
   next move. Do not combine a split with behavior changes.

## Portability

Android/Termux is the primary target. Tool paths resolve from `PATH` or
`PROJECT_YT_*_PATH` overrides. Hardware acceleration is capability-gated. The
bundled `assets/fonts/DejaVuSans-Bold.ttf` provides caption fonts when system
fonts are absent. When FFmpeg lacks `drawtext`, rendering uses a filter
fallback so output still completes.
