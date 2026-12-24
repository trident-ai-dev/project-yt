# API provider setup

Project YT separates language-model providers from media-source API credentials. Configure both in the local web UI under **Settings**.

## LLM providers

Add a provider under **Settings → LLM Providers**. Supported provider types are OpenAI-compatible endpoints, Anthropic, and Ollama. Enter the endpoint, model, and key required by the service.

Ollama requires an already-running, reachable Ollama service. Cloud transcription and media services may still be required by the production pipeline.

## NVIDIA Parakeet CTC transcription

Project YT uses NVIDIA Parakeet CTC as a cloud transcription service. Add an enabled NVIDIA provider and save its API key. The ASR provider selector recognizes a provider when its name contains “NVIDIA” or its endpoint is on an NVIDIA domain. Multiple enabled NVIDIA providers can be kept for priority-ordered failover.

A director/LLM key is not automatically an NVIDIA ASR key.

## Media providers

Media credentials are configured independently under **Settings → Media APIs**.

| Category | Supported providers |
|---|---|
| Stock footage | Pexels, Pixabay, Coverr |
| Sound effects | Soundza, Freesound |
| Music | Soundza, Freesound |

Use the UI health checks or `ytkeys --check` to validate saved credentials. The status command does not display secret values.

## Local credential storage

The private runtime home is `~/.project-yt/` by default (override with `PROJECT_YT_HOME`). The media provider secret file is `secrets.json`; the app writes it with owner-only permissions where supported.

Never commit this file, paste keys into issue reports, or include it in screenshots. If a key is exposed, revoke or rotate it with the provider. Removing a credential from a later Git commit does not make a previously exposed secret safe.
