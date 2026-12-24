# Architecture overview

Project YT separates the local UI/server, production pipeline, service adapters, and persistent runtime state.

## Production request flow

1. The browser UI submits narration and generation options to the local FastAPI server.
2. The server creates a project manifest and starts or resumes the job.
3. The planning layer creates one global production plan with chapters and bounded work units.
4. Cloud transcription produces a word-level timestamped transcript through the Parakeet CTC adapter.
5. Acquisition searches enabled stock, SFX, and music sources, normalizes candidates, applies relevance and technical checks, and downloads selected assets.
6. The audio director and timeline align narration, visuals, music, and sound effects.
7. Rendering and output checks produce the completed video. Project checkpoints support recovery after interruptions.
8. Progress events and logs are streamed to the browser UI.

## Main directories

- `app/config.py`: public defaults, settings, and secret-management helpers.
- `app/llm/`: provider adapters, model selection, orchestration, caching, and usage metrics.
- `app/mcp/`: source registry, normalization, ranking, resilience, and candidate review.
- `app/transcription/`: cloud transcription and result normalization.
- `app/media/`: FFmpeg wrappers, downloads, and hardware detection.
- `app/pipeline/`: shared planning, execution, and rendering helpers.
- `ytv2/`: current production pipeline and server API.
- `server/`: compatibility entry point and bundled browser UI.
- `bootstrap/`: environment diagnostics and dependency setup.
- `launcher/`: Termux command-line entry points.

## Runtime configuration

The source tree is intended to remain separate from runtime state. The runtime home is selected with `PROJECT_YT_HOME` or defaults to `~/.project-yt`. Secret values are stored outside the source checkout.

## Portability

Android/Termux is the primary target. Media tool paths resolve from `PATH` or explicit `PROJECT_YT_*_PATH` overrides. Hardware acceleration is capability-gated; unsupported paths should use available software render paths.
