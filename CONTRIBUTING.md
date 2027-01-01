# Contributing

Thank you for helping Project YT. Please follow
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) in all project spaces.

## Ways to help

- Report a bug with the GitHub bug report form.
- Request a feature with the feature request form.
- Improve docs, tests, provider adapters, render reliability or the Android app.
- Verify a release on your phone and share safe feedback.

## Before you send code

1. Open an issue for large changes so the design can be discussed first.
2. Keep pull requests focused on one problem.
3. Add or update tests for behavior changes.
4. Run the checks locally:

   ```bash
   python -m compileall -q app ytv2 server bootstrap
   PROJECT_YT_HOME=/tmp/project-yt-test python -m pytest tests/unit/test_audit_hardening_regressions.py tests/unit/test_ytv2_retrieval.py tests/integration/test_api.py -q
   ```

   For a wider run:

   ```bash
   PROJECT_YT_HOME=/tmp/project-yt-test python -m pytest tests/unit -q
   ```

5. Update docs when behavior, setup, permissions or commands change.
6. Fill in the pull request template with what changed and how you checked it.

## Never commit

- API keys, tokens, cookies, passwords, private keys or keystores.
- Runtime state from `~/.project-yt/` or test outputs.
- Personal audio, user media, generated videos, channel artwork or private logs.
- Real provider responses with account data.

Do not add code that bypasses provider access controls, quotas, billing or
asset licensing.

## License

By contributing, you agree that your contributions are licensed under the MIT
License in [LICENSE](LICENSE).
