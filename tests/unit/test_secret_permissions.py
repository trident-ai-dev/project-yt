from __future__ import annotations

import stat

from ytv2 import config


def test_secret_store_is_owner_only_after_atomic_write(tmp_path, monkeypatch):
    secret_file = tmp_path / "secrets.json"
    monkeypatch.setattr(config, "SECRETS", secret_file)
    config.atomic_json(secret_file, {"provider-id": "test-only-value"})
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    assert config.secrets() == {"provider-id": "test-only-value"}
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
