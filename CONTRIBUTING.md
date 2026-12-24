# Contributing

1. Open an issue describing the problem or proposed change.
2. Keep pull requests focused and include tests for behavior changes.
3. Never add real credentials, runtime settings, user media, generated videos, private logs, or personal artwork.
4. Run the unit suite before opening a pull request:

   ```bash
   PROJECT_YT_HOME=/tmp/project-yt-test python -m pytest tests/unit -q
   ```

5. Include reproducible steps and sanitized diagnostics.

Do not add code that bypasses provider access controls, quotas, or asset licensing.
