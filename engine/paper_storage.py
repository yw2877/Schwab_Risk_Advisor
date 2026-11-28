from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_directory: ContextVar[Path | None] = ContextVar("paper_directory", default=None)


@contextmanager
def paper_storage(directory: Path | None):
    token = _directory.set(directory)
    try:
        yield
    finally:
        _directory.reset(token)


def paper_path(default: Path) -> Path:
    directory = _directory.get()
    return directory / default.name if directory is not None else default
