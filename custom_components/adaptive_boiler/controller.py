"""Decides when the valve should be open. Pure Python, no HA imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise, product
from math import ceil, exp, floor

import numpy as np

from .model import (
    ARCHIVE_DAYS,
    ARCHIVE_HEATED,
    DT,
    HISTORY_SLOTS,
    FLAT,
    MAX_FILL,
    SLOT_SEC,
    SLOTS_PER_DAY,
    WEEK_HOURS,
    Day,
    FitResult,
    Sample,
    ThermalModel,
    fit,
    week_hour,
)

HORIZON = 72  # slots the planner looks ahead (6 h)
LONG_HORIZON = 120  # slots when the target changes: warming up takes long (10 h)
WAIT = (*range(13), 15, 18, 24, 30, 36)  # slots until the next movement
RUN = (*range(1, 13), 15, 18, 24, 30, 36, 48)  # slots until the one after
# Before a rise also plans that hold the room with a short run, pause, and then
# warm it up with a long one: slots to wait, of the run, the pause and the run.
TWICE = tuple(
    product(
        (0, 3, 6, 12, 18, 24, 36),
        (3, 6, 9, 12, 18),
        (6, 12, 18, 24, 36),
        (6, 12, 18, 24, 36, 48),
    )
)
SWITCH_COST = 0.01  # °C²h per valve movement
MAX_DRIFT = 2.0  # °C/h
MAX_MISS = 0.15  # °C per slot that may count as drift
DRIFT_LAG = 4.0  # hours until sun, wind or an airing is mostly over
DRIFT_K = exp(-DT / DRIFT_LAG)
SAFETY_BAND = 2.0  # °C around the target where learned control is allowed


def wanted_setpoint(
    valve_open: bool,
    t_ctrl: float,
    target: float,
    current: float | None,
    *,
    hysteresis: float,
    step: float,
    low: float,
    high: float,
    push: int = 0,
) -> float:
    """Return the setpoint that puts a ±hysteresis thermostat in a valve state.

    `push` moves the setpoint further by that many steps, for a thermostat
    that did not follow: it may decide on a finer temperature than it reports.

    The setpoint stays as close to the measured temperature as the thermostat
    allows. If Home Assistant stops, the thermostat then ends the heating (or
    the pause) by itself after a small temperature change. It also never moves
    to the wrong side of the target, so in the worst case the thermostat works
    as it would without this integration.
    """
    eps = 1e-6
    if valve_open:
        need = max(ceil((t_ctrl + hysteresis) / step - eps), ceil(target / step - eps))
        need += push
        value = need * step
        keep = current is not None and value - eps <= current <= value + step + eps
    else:
        need = min(floor((t_ctrl - hysteresis) / step + eps), floor(target / step + eps))
        need -= push
        value = need * step
        keep = current is not None and value - step - eps <= current <= value + eps
    if keep:
        return current
    return round(min(high, max(low, value)), 2)


def thermostat_valve(
    t_ctrl: float, setpoint: float, hysteresis: float, was_open: bool
) -> bool:
    """Return the valve state a ±hysteresis thermostat ends up in."""
    if t_ctrl <= setpoint - hysteresis + 1e-6:
        return True
    if t_ctrl >= setpoint + hysteresis - 1e-6:
        return False
    return was_open


@dataclass
class Engine:
    """Tracks the house state, plans valve movements and learns."""

    min_run: int = 3  # slots the valve keeps a state
    model: ThermalModel = field(default_factory=ThermalModel)
    history: list[Sample] = field(default_factory=list)
    archive: list[Day] = field(default_factory=list)  # heated days, oldest first
    t_est: float | None = None  # filtered room temperature
    profile: tuple[float, ...] = FLAT  # °C/h expected at each hour of the week
    shift: int = 0  # slots the local clock is ahead of UTC
    drift: float = 0.0  # °C/h that neither model nor profile explain right now
    heat: float = 0.0  # floor heat, 0..1
    walls: float = 0.0  # wall temperature
    valve: bool = False  # planned state
    held: int = 99  # slots since the last planned movement
    fits: int = 0
    error: float | None = None
    archived: int = 0  # archived days the present model was learned from

    def step(
        self,
        now: float,
        t_in: float,
        t_out: float,
        valve_share: float,
        target: float | np.ndarray | None,
    ) -> bool:
        """Process one finished slot and return the valve state for the next.

        Without a target the engine only watches, and follows the valve. The
        target is one temperature, or one for each slot to look ahead.
        """
        slot = int(now // SLOT_SEC)
        last = self.history[-1].slot if self.history else None
        if slot == last:
            return self.valve
        if last is not None and slot < last:
            # The clock was set back: drop what was recorded "in the future".
            self.history = [s for s in self.history if s.slot < slot]
            today = slot // SLOTS_PER_DAY
            self.archive = [d for d in self.archive if d.number < today]
            last = self.t_est = None
        self.history.append(
            Sample(slot, round(t_in, 3), round(t_out, 2), round(valve_share, 3))
        )
        del self.history[:-HISTORY_SLOTS]
        self.held += 1 if last is None else slot - last
        self._advance(last)
        if target is None:
            self.valve, self.held = valve_share > 0.5, 99
        else:
            self.plan(target, t_out)
        return self.valve

    def _advance(self, last: int | None) -> None:
        """Move the hidden state on to the newest sample."""
        sample = self.history[-1]
        if self.t_est is None or last is None or sample.slot - last > MAX_FILL:
            self.t_est = self.walls = sample.t_in
            self.drift = 0.0
            self.heat = float(self.model.steady_duty(sample.t_in, sample.t_out))
            return
        for _ in range(sample.slot - last):
            self._observe(sample.t_in, sample.t_out)

    def _recorded_valve(self, back: int) -> float:
        """Return the valve share `back` slots ago."""
        return self.history[max(0, len(self.history) - 1 - back)].valve

    def _observe(self, t_in: float, t_out: float) -> None:
        """Update the filtered temperature and the unexplained drift."""
        m = self.model
        predicted = self.t_est + DT * (
            m.rate(self.t_est, t_out, self.heat, self.walls)
            + self.drift
            + float(self._expected(-1, 1)[0])
        )
        self.walls += m.mass_k * (self.t_est - self.walls)
        self.heat += m.heat_k * (self._recorded_valve(m.delay) - self.heat)
        miss = t_in - predicted
        if abs(miss) > 1.0:  # a sensor jump says nothing about the drift
            self.t_est = t_in
            return
        miss = max(-MAX_MISS, min(MAX_MISS, miss))
        keep = 0.85 if self._resolution() <= 0.2 else 0.92
        self.t_est = predicted + (1 - keep**2) * miss
        drift = self.drift * DRIFT_K + (1 - keep) ** 2 / DT * miss
        self.drift = max(-MAX_DRIFT, min(MAX_DRIFT, drift))

    def _expected(self, start: int, count: int) -> np.ndarray:
        """Return the weekly profile for slots counted from the newest one."""
        slots = self.history[-1].slot + start + np.arange(count) + 0.5
        hours = week_hour(slots, self.shift) - 0.5  # values belong to mid-hour
        values = [*self.profile, self.profile[0]]
        return np.interp(hours % WEEK_HOURS, np.arange(WEEK_HOURS + 1), values)

    def pattern(self) -> list[float]:
        """Return the profile of the present local day, hour by hour."""
        if not self.history:
            return [0.0] * 24
        day = int(week_hour(self.history[-1].slot + 1, self.shift)) // 24 * 24
        return [round(v, 2) for v in self.profile[day : day + 24]]

    def _resolution(self) -> float:
        """Return the smallest temperature change seen in the last day."""
        recent = [s.t_in for s in self.history[-SLOTS_PER_DAY:]]
        steps = [abs(a - b) for a, b in pairwise(recent) if abs(a - b) > 1e-3]
        return min(steps, default=0.1)

    def _simulate(self, valves: np.ndarray, t_out: float) -> np.ndarray:
        """Return future temperatures for valve plans of shape (plan, slot)."""
        m = self.model
        horizon = valves.shape[1]
        # Movements already made that have not reached the floor yet.
        pending = [self._recorded_valve(m.delay - 1 - i) for i in range(m.delay)]
        plans = len(valves)
        source = np.hstack([np.tile(pending, (plans, 1)), valves])[:, :horizon]
        t = np.full(plans, self.t_est)
        heat = np.full(plans, self.heat)
        walls = np.full(plans, self.walls)
        drift = self.drift
        expected = self._expected(0, horizon)
        out = np.empty((plans, horizon))
        for i in range(horizon):
            change = DT * (m.rate(t, t_out, heat, walls) + drift + expected[i])
            drift *= DRIFT_K
            walls = walls + m.mass_k * (t - walls)
            t = t + change
            heat = heat + m.heat_k * (source[:, i] - heat)
            out[:, i] = t
        return out

    def needed_duty(
        self, target: float | np.ndarray, t_out: float
    ) -> float | np.ndarray:
        """Return the valve share that holds the target over the horizon."""
        extra = self.drift
        if self.history:
            extra += float(self._expected(0, HORIZON).mean())
        return self.model.steady_duty(target, t_out, extra)

    def plan(self, target: float | np.ndarray, t_out: float) -> None:
        """Pick the valve plan that keeps the room closest to the target.

        A plan keeps the present state for a while, then the opposite one, and
        then the share that would hold the target. Only its first slot is used;
        the next slot plans again with a new measurement. When the target rises
        within the horizon, the plans in TWICE compete as well.
        """
        duty = self.needed_duty(target, t_out)
        hold = max(0, self.min_run - self.held)
        plans = [
            (wait, run, 0, 0)
            for wait in WAIT
            if wait >= hold
            for run in RUN
            if run >= self.min_run
        ]
        slots = np.arange(np.size(target) if np.ndim(target) else HORIZON)
        if np.ptp(target) > 0:
            shortest = np.array([hold, *[self.min_run] * 3])
            plans += [plan for plan in TWICE if np.all(plan >= shortest)]
        wait, *ends = np.cumsum(plans, axis=1).T[:, :, None]
        now, other = float(self.valve), float(not self.valve)
        valves = np.select(
            [slots < wait, slots < ends[0], slots < ends[1], slots < ends[2]],
            [now, other, now, other],
            duty,
        )
        cost = DT * ((self._simulate(valves, t_out) - target) ** 2).sum(axis=1)
        # Moving right away must beat waiting by more than the wear it causes.
        cost += SWITCH_COST * (wait[:, 0] == 0)
        if plans[int(np.argmin(cost))][0] == 0:
            self.valve = not self.valve
            self.held = 0

    def forecast(
        self, t_out: float, target: float | np.ndarray, slots: int = 12
    ) -> float | None:
        """Return the expected temperature `slots` ahead."""
        if self.t_est is None or not self.history:
            return None
        duty = self.needed_duty(target, t_out)
        valves = np.empty((1, slots))
        valves[0] = duty[:slots] if np.ndim(duty) else duty
        valves[0, : self.min_run] = float(self.valve)
        return float(self._simulate(valves, t_out)[0, slots - 1])

    def archive_days(self) -> bool:
        """Archive the finished heated days; return whether there were any."""
        if not self.history:
            return False
        today = self.history[-1].slot // SLOTS_PER_DAY
        known = self.archive[-1].number if self.archive else -1
        days: dict[int, list[Sample]] = {}
        for sample in self.history:
            number = sample.slot // SLOTS_PER_DAY
            if known < number < today:
                days.setdefault(number, []).append(sample)
        new = [
            Day.from_samples(samples)
            for samples in days.values()
            if sum(s.valve for s in samples) >= ARCHIVE_HEATED
        ]
        self.archive.extend(new)
        while self.archive and self.archive[0].number < today - ARCHIVE_DAYS:
            del self.archive[0]
        return bool(new)

    def forget(self) -> None:
        """Drop everything learned and recorded; the valve plan stays."""
        fresh = Engine(min_run=self.min_run, valve=self.valve, shift=self.shift)
        self.__dict__.update(fresh.__dict__)

    def learn(self) -> FitResult:
        """Fit the model (slow; run in an executor)."""
        return fit(list(self.history), self.model, list(self.archive), self.shift)

    def apply_fit(self, result: FitResult) -> None:
        """Adopt a learning result and replay the last day with it."""
        if not result.accepted:
            return
        self.fits += 1
        self.error = result.error
        self.archived = result.archived
        self.profile = result.profile
        self.model = result.model
        self.replay()

    def replay(self) -> None:
        """Rebuild the hidden state from the last day of history."""
        full, self.history = self.history, []
        self.t_est = None
        last = None
        for sample in full[-SLOTS_PER_DAY:]:
            self.history.append(sample)
            self._advance(last)
            last = sample.slot
        self.history = full
