"""Clock abstraction so business code never calls ``datetime.now``."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    """Injected time source."""

    def now_utc(self) -> datetime:
        """Return the current UTC time with microsecond precision."""
        ...

    def monotonic_ms(self) -> int:
        """Return the absolute monotonic clock value in milliseconds."""
        ...


class SystemClock:
    """Production ``Clock`` backed by the operating system clocks."""

    def now_utc(self) -> datetime:
        return datetime.now(UTC)

    def monotonic_ms(self) -> int:
        return int(time.monotonic() * 1000)
