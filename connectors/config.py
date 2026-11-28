from __future__ import annotations

import os
from pathlib import Path


def env_file_path(default: str | Path = ".env") -> Path:
    return Path(os.environ.get("APP_ENV_FILE") or default)


def load_dotenv(path: str | Path | None = None) -> None:
    env_path = Path(path) if path is not None else env_file_path()
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def configured(name: str) -> bool:
    return bool(env(name))
