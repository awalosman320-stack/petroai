"""Database engine and sessions.

One engine is shared per database URL, so repeated service creation (e.g. on every
Streamlit rerun) does not open new connection pools. ``dispose_all`` closes them; on
Windows an open SQLite file cannot be moved or deleted.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from petroai.storage.models import Base

_ENGINES: dict[str, Engine] = {}
_LOCK = threading.Lock()


def get_engine(url: str) -> Engine:
    with _LOCK:
        if url not in _ENGINES:
            engine = create_engine(url, future=True)
            Base.metadata.create_all(engine)
            _ENGINES[url] = engine
        return _ENGINES[url]


def dispose_all() -> None:
    """Close every pooled connection (used at shutdown and between tests)."""
    with _LOCK:
        for engine in _ENGINES.values():
            engine.dispose()
        _ENGINES.clear()


class Database:
    def __init__(self, url: str) -> None:
        self.engine: Engine = get_engine(url)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self._sessions()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
