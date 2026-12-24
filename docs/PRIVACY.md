# Privacy and data handling

Project YT is a local Android/Termux application with cloud integrations.

## Data stored on the phone

The private runtime home defaults to `~/.project-yt/`. It may contain:

- API credentials in secret storage
- provider and application settings
- project manifests, transcripts, checkpoints, and job state
- downloaded footage, sound effects, music, and temporary media
- render intermediates, final outputs, logs, provider health, and caches

The runtime home is separate from the Git checkout. Keep it private. The local web server binds to `127.0.0.1` by default.

## Data sent to external providers

Depending on configuration and the generation workflow, Project YT may send:

- narration audio to NVIDIA Parakeet CTC for transcription
- planning/review prompts and relevant project context to your configured LLM
- media search queries and download requests to stock, SFX, and music sources
- media metadata or samples to enabled review services

Review each service's terms, retention, and data-processing policy. Do not submit content without the necessary rights and consent.

## Public repository boundaries

A public checkout must not contain API keys, tokens, cookies, passwords, private keys, local runtime directories, personal narration, user media, channel artwork, generated videos, local logs, or account configuration. Before filing a public issue, remove private paths, credentials, personal transcripts, and private media URLs from diagnostic output.
