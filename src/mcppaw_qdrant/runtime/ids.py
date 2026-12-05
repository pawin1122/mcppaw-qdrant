"""Identifier generation behind an injectable protocol."""

from __future__ import annotations

import uuid
from typing import Protocol


class IdGenerator(Protocol):
    """Injected identifier source; production code never calls ``uuid.uuid4``."""

    def uuid4(self) -> uuid.UUID:
        """Return a fresh version-4 UUID."""
        ...

    def request_id(self) -> str:
        """Return a request id in canonical lowercase hyphenated form."""
        ...

    def writer_token(self) -> str:
        """Return a writer token in canonical lowercase hyphenated form."""
        ...


class Uuid4Generator:
    """Production ``IdGenerator`` backed by:func:`uuid.uuid4`."""

    def uuid4(self) -> uuid.UUID:
        return uuid.uuid4()

    def request_id(self) -> str:
        return str(self.uuid4())

    def writer_token(self) -> str:
        return str(self.uuid4())
