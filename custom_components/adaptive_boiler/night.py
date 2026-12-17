"""The hours in which the room may be cooler. Pure Python, no HA imports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta


@dataclass(frozen=True)
class Night:
    """A daily period, in local time, with a lower target."""

    start: time
    end: time
    drop: float  # °C below the usual target

    def covers(self, moment: datetime) -> bool:
        """Return whether a local time lies in the period."""
        at = moment.time()
        if self.start < self.end:
            return self.start <= at < self.end
        return at >= self.start or at < self.end

    def ends_after(self, moment: datetime) -> datetime:
        """Return the next end of the period after a local time."""
        end = datetime.combine(moment.date(), self.end, moment.tzinfo)
        return end if end > moment else end + timedelta(days=1)
