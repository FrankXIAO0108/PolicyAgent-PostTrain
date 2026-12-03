"""Publish complete bytes once to a new path on the same filesystem."""

import os
import tempfile
from pathlib import Path


def publish_new(temporary: Path, path: Path) -> None:
    """Atomically publish within one filesystem without overwriting a competing writer."""
    if os.name == "nt":
        # Windows rename refuses an existing destination; hard links can be
        # unavailable on otherwise writable volumes or in an AppContainer.
        os.rename(temporary, path)
    else:
        os.link(temporary, path)


def write_new(path: Path, value: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(value)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        publish_new(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
