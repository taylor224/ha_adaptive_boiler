"""Thermal model of the house and the code that learns it.

No Home Assistant imports, so it can be tested on its own.

The model describes a floor-heated room with three states:

    floor heat  dH/dt = (valve(t - delay) - H) / lag
    room        dT/dt = loss * (T_out - T) + gain * H + mass * (M - T) + bias
    walls       dM/dt = (T - M) / mass_lag

``loss`` covers insulation and draughts, ``gain`` is how strongly a fully
heated floor warms the room, ``mass`` is how strongly walls, floor and
furniture pull the room back to its recent average, ``bias`` is the average of
sun, people and appliances. ``delay`` and ``lag`` describe how late the floor
reacts to the valve.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from math import exp, log

import numpy as np

SLOT_MIN = 5
SLOT_SEC = SLOT_MIN * 60
SLOTS_PER_DAY = 24 * 60 // SLOT_MIN
DT = SLOT_MIN / 60  # hours

HISTORY_SLOTS = 21 * SLOTS_PER_DAY
MAX_FILL = 6  # longest gap, in slots, that is interpolated

WINDOW = 48  # slots simulated per learning window (4 h)
STRIDE = 12  # slots between window starts
POINTS = 3  # slots between compared temperatures
WARMUP = 36  # slots after a gap during which the floor state is a guess
MIN_WINDOWS = 8
MIN_HEATED_H = 3.0  # hours of open valve needed to learn anything about it
HALF_LIFE_DAYS = 7.0
MAX_DELAY = 8  # slots

# Days older than the history are archived and used again when the weather is
# alike: the heating water, the sun and the draughts change with the seasons.
ARCHIVE_DAYS = 5 * 365
ARCHIVE_HEATED = 6  # slots of open valve that make a day worth keeping
ALIKE_OUT = 3.0  # °C difference of the daily outdoor mean that still counts
ALIKE_WEIGHT = 0.5  # weight of such a day compared with today
ALIKE_HALF_LIFE = 2 * 365.0  # days; houses change over the years
ALIKE_DAYS = 40  # archived days used for one fit
WORSE = 1.15  # error ratio on recent days that rules the archive out

# What sun and habits add to the model at each hour of the local week.
PROFILE_PRIOR = 2.0  # days without any pattern that the data has to outweigh
PROFILE_LIMIT = 1.5  # °C/h
WEEK_HOURS = 7 * 24
WEEKEND = (5, 6)  # Saturday and Sunday; Monday is 0
WEEKEND_PRIOR = 2.0  # the same for what sets working days and the weekend apart
WEEKEND_HALF_LIFE_DAYS = 28.0  # a weekend comes round only once a week
FLAT = (0.0,) * WEEK_HOURS


@dataclass(frozen=True)
class ThermalModel:
    """Model parameters; rates are per hour, lags in hours, delay in slots."""

    loss: float = 0.08
    gain: float = 7.0
    mass: float = 1.2
    lag: float = 2.0
    mass_lag: float = 3.0
    bias: float = 0.1
    delay: int = 2

    def rate(self, t_in, t_out, heat, walls):
        """Return the room temperature change in °C/h (also for arrays)."""
        return (
            self.loss * (t_out - t_in)
            + self.gain * heat
            + self.mass * (walls - t_in)
            + self.bias
        )

    def steady_duty(self, target, t_out: float, extra: float = 0.0):
        """Return the valve share that holds the target (also for arrays)."""
        need = -(self.loss * (t_out - target) + self.bias + extra)
        return np.clip(need / self.gain, 0.0, 1.0)

    @property
    def heat_k(self) -> float:
        """Return the share of the floor lag passed in one slot."""
        return 1 - exp(-DT / self.lag)

    @property
    def mass_k(self) -> float:
        """Return the share of the wall lag passed in one slot."""
        return 1 - exp(-DT / self.mass_lag)

    def as_dict(self) -> dict[str, float]:
        """Return a JSON-serialisable copy."""
        return asdict(self)


# Parameters fitted on a log scale (so they stay positive) and then the bias,
# with the spread each may show around the defaults before the data has to
# argue for it, and hard limits.
LOGS = ("loss", "gain", "mass", "lag", "mass_lag")
SPREAD = np.array([0.6, 0.6, 0.6, 0.4, 0.4, 0.3])
LOW = np.array([*np.log([0.003, 0.3, 0.05, 0.3, 1.0]), -2.0])
HIGH = np.array([*np.log([0.8, 60.0, 5.0, 8.0, 12.0]), 2.0])


def _pack(model: ThermalModel) -> np.ndarray:
    return np.array([*(log(getattr(model, n)) for n in LOGS), model.bias])


def _unpack(values: np.ndarray, delay: int) -> ThermalModel:
    numbers = dict(zip(LOGS, np.exp(values[:5]).tolist(), strict=True))
    return ThermalModel(**numbers, bias=float(values[5]), delay=delay)


@dataclass(frozen=True)
class Sample:
    """One five-minute slot: temperatures at its end, valve share during it."""

    slot: int
    t_in: float
    t_out: float
    valve: float


@dataclass(frozen=True)
class Day:
    """One archived UTC day, rows of [slot, t_in, t_out, valve]."""

    number: int
    rows: np.ndarray

    @classmethod
    def from_samples(cls, samples: list[Sample]) -> Day:
        """Pack the samples of one day."""
        rows = [(s.slot, s.t_in, s.t_out, s.valve) for s in samples]
        return cls(samples[0].slot // SLOTS_PER_DAY, np.array(rows, np.float32))

    @property
    def t_out(self) -> float:
        """Return the mean outdoor temperature."""
        return float(self.rows[:, 2].mean())

    def as_list(self) -> list:
        """Return a compact JSON-serialisable form."""
        scaled = np.rint(self.rows[:, 1:] * (100, 10, 100)).astype(int)
        offsets = self.rows[:, 0].astype(int) - self.number * SLOTS_PER_DAY
        return [self.number, offsets.tolist(), *scaled.T.tolist()]

    @classmethod
    def from_list(cls, data: list) -> Day:
        """Read what as_list wrote."""
        number, offsets, *columns = data
        slots = np.array(offsets) + number * SLOTS_PER_DAY
        values = np.array(columns).T / (100, 10, 100)
        return cls(number, np.column_stack([slots, values]).astype(np.float32))


@dataclass(frozen=True)
class FitResult:
    """Outcome of one learning run."""

    model: ThermalModel
    accepted: bool
    windows: int
    error: float | None = None  # typical 3 h prediction error of `model`
    archived: int = 0  # archived days the model was learned from
    profile: tuple[float, ...] = FLAT  # °C/h per hour of the day


def to_rows(samples: list[Sample]) -> np.ndarray:
    """Return samples as rows of [slot, t_in, t_out, valve]."""
    return np.array([(s.slot, s.t_in, s.t_out, s.valve) for s in samples], float)


def split_segments(data: np.ndarray) -> list[np.ndarray]:
    """Return gap-free [slot, t_in, t_out, valve] arrays; fill short gaps."""
    cuts = np.flatnonzero(np.diff(data[:, 0]) > MAX_FILL) + 1
    out = []
    for part in np.split(data, cuts):
        slots = np.arange(part[0, 0], part[-1, 0] + 1)
        columns = [np.interp(slots, part[:, 0], part[:, i]) for i in (1, 2, 3)]
        out.append(np.column_stack([slots, *columns]))
    return out


def floor_heat(valve: np.ndarray, model: ThermalModel) -> np.ndarray:
    """Return the floor heat at the end of every slot."""
    k, delay = model.heat_k, model.delay
    # The floor before the recording is unknown: assume typical use.
    start = heat = float(valve[:SLOTS_PER_DAY].mean())
    source = np.concatenate([np.full(delay, start), valve])[: len(valve)].tolist()
    out = [heat]
    for u in source[1:]:
        heat += k * (u - heat)
        out.append(heat)
    return np.array(out)


def wall_temperature(t_in: np.ndarray, model: ThermalModel) -> np.ndarray:
    """Return the wall temperature at the end of every slot."""
    k = model.mass_k
    walls = float(t_in[:WARMUP].mean())
    out = []
    for t in t_in.tolist():
        out.append(walls)
        walls += k * (t - walls)
    return np.array(out)


def _noise(resolution: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the whitening matrix and covariance of a window's deviations.

    Even a perfect model misses: the first temperature is rounded, and sun,
    wind and people change the drift during the window. Describing that keeps
    the fit from explaining it with wrong parameters.
    """
    h = np.arange(1, WINDOW // POINTS + 1) * POINTS * DT
    early, late = np.minimum.outer(h, h), np.maximum.outer(h, h)
    read = 0.03**2 + resolution**2 / 12
    cov = (
        read * np.eye(len(h))
        + read
        + 0.15**2 * np.outer(h, h)  # unexplained drift at the start
        + 0.10**2 * early  # short events
        + 0.15**2 * early**2 * (3 * late - early) / 6  # drift that changes
    )
    return np.linalg.inv(np.linalg.cholesky(cov)), cov


def alike(t_out: np.ndarray, now: float, age: np.ndarray) -> np.ndarray:
    """Return how much days count because their weather was like today's."""
    near = np.exp(-0.5 * ((t_out - now) / ALIKE_OUT) ** 2)
    return ALIKE_WEIGHT * near * 0.5 ** (age / ALIKE_HALF_LIFE)


def choose_days(archive: list[Day], now: float, today: int) -> list[Day]:
    """Return the archived days that tell most about the present weather."""
    if not archive:
        return []
    t_out = np.array([d.t_out for d in archive])
    age = today - np.array([d.number for d in archive], float)
    weight = alike(t_out, now, age)
    best = np.argsort(-weight)[:ALIKE_DAYS]
    return [archive[i] for i in sorted(best) if weight[i] > 0.1 * ALIKE_WEIGHT]


class _Windows:
    """Recorded rows cut into simulation windows."""

    def __init__(self, rows: np.ndarray) -> None:
        self.segments = split_segments(rows)
        starts, ages = [], []
        self.newest = newest = rows[-1, 0]
        for n, seg in enumerate(self.segments):
            for i in range(WARMUP, len(seg) - WINDOW, STRIDE):
                starts.append((n, i))
                ages.append((newest - seg[i, 0]) / SLOTS_PER_DAY)
        self.starts = starts
        self.ages = np.array(ages)
        if not starts:
            return
        steps = np.arange(WINDOW + 1)
        offsets = np.cumsum([0] + [len(s) for s in self.segments])
        self.index = np.array([offsets[n] + i for n, i in starts])[:, None] + steps
        joined = np.concatenate(self.segments)
        self.t_in = joined[:, 1][self.index]
        self.t_out = joined[:, 2][self.index]
        changes = np.abs(np.diff(joined[:, 1]))
        changes = changes[changes > 1e-3]
        self.resolution = float(changes.min()) if len(changes) else 0.1
        # A rounded start temperature is improved with its neighbours.
        before = joined[:, 1][self.index[:, :1] - np.arange(3)]
        self.start = before.mean(axis=1)
        # Mean outdoor temperature of the day each window belongs to.
        day = joined[:, 0].astype(int) // SLOTS_PER_DAY
        self._first_day = day.min()
        first = day - self._first_day
        count = np.bincount(first)
        self._day_mean = np.bincount(first, joined[:, 2]) / np.maximum(count, 1)
        self.day_out = self.out_of(joined[:, 0][self.index[:, 0]])
        self.now_out = float(rows[-SLOTS_PER_DAY:, 2].mean())

    def out_of(self, slots: np.ndarray) -> np.ndarray:
        """Return the mean outdoor temperature of the days of these slots."""
        return self._day_mean[slots.astype(int) // SLOTS_PER_DAY - self._first_day]

    def misses(self, model: ThermalModel) -> np.ndarray:
        """Return measured minus simulated temperatures per window."""
        heat = np.concatenate([floor_heat(s[:, 3], model) for s in self.segments])
        walls = np.concatenate([wall_temperature(s[:, 1], model) for s in self.segments])
        heat, m = heat[self.index], walls[self.index[:, 0]]
        t, k = self.start.copy(), model.mass_k
        out = []
        for i in range(WINDOW):
            change = DT * model.rate(t, self.t_out[:, i], heat[:, i], m)
            m = m + k * (t - m)
            t = t + change
            if (i + 1) % POINTS == 0:
                out.append(self.t_in[:, i + 1] - t)
        return np.column_stack(out)


def week_hour(slots: np.ndarray | float, shift: int) -> np.ndarray | float:
    """Return the hour of the local week of UTC slots; Monday 00:00 is 0.

    `shift` is the number of slots the local clock is ahead of UTC.
    """
    hour = 60 // SLOT_MIN
    return ((slots + shift) / hour + 3 * 24) % WEEK_HOURS  # 1 January 1970: Thursday


def as_week(profile: Sequence[float], shift: int) -> tuple[float, ...]:
    """Return a stored profile as one of the local week.

    Before 1.6.0 it had one value for each hour of the UTC day.
    """
    if len(profile) == WEEK_HOURS:
        return tuple(profile)
    if len(profile) != 24:
        return FLAT
    hours = (np.arange(WEEK_HOURS) - shift * DT) % 24
    return tuple(np.interp(hours, np.arange(25), [*profile, profile[0]]).round(4).tolist())


def week_profile(
    windows: _Windows, model: ThermalModel, shift: int = 0
) -> tuple[float, ...]:
    """Return the typical rate the model misses at each hour of the local week.

    Counts the same days as the fit does: the recent ones and those with
    similar weather, so the sun of the present season. Medians keep single
    events such as airing or a broken sensor out.

    What all days share is learned from the last days, as it changes with
    the weather. How working days and the weekend differ from that is learned
    from a longer time, as a weekend comes round only once a week. Single
    weekdays are not told apart: one day a week is too little to tell a habit
    from a single event, and the room was kept less steady with it.
    """
    hour = 60 // SLOT_MIN
    newest = windows.newest
    hours, misses, ages, outs = [], [], [], []
    for seg in windows.segments:
        if len(seg) <= WARMUP + hour:
            continue
        t_in, t_out = seg[:, 1], seg[:, 2]
        heat = floor_heat(seg[:, 3], model)
        rate = model.rate(t_in, t_out, heat, wall_temperature(t_in, model))
        summed = np.concatenate([[0.0], np.cumsum(rate)])
        start = np.arange(WARMUP, len(seg) - hour)
        miss = t_in[start + hour] - t_in[start]
        miss = miss - (summed[start + hour] - summed[start]) / hour
        hours.append(week_hour(seg[start, 0] + hour // 2, shift).astype(int))
        misses.append(miss)
        ages.append((newest - seg[start, 0]) / SLOTS_PER_DAY)
        outs.append(windows.out_of(seg[start, 0]))
    if not hours:
        return FLAT
    hours, misses, ages, outs = map(np.concatenate, (hours, misses, ages, outs))
    like = alike(outs, windows.now_out, ages)
    quick = np.maximum(0.5 ** (ages / HALF_LIFE_DAYS), like)
    slow = np.maximum(0.5 ** (ages / WEEKEND_HALF_LIFE_DAYS), like)

    def towards(base: float, here: np.ndarray, trust: np.ndarray, prior: float) -> float:
        """Move from `base` to the typical miss of some samples, as far as they count."""
        miss, trust = misses[here], trust[here]
        weight = trust.sum()
        if not weight:
            return base
        order = np.argsort(miss)
        middle = np.searchsorted(np.cumsum(trust[order]), weight / 2)
        typical = float(np.clip(miss[order][middle], -PROFILE_LIMIT, PROFILE_LIMIT))
        return base + (typical - base) * weight / (weight + prior * hour)

    weekend, of_day = np.isin(hours // 24, WEEKEND), hours % 24
    profile = [0.0] * WEEK_HOURS
    for h in range(24):
        now = of_day == h
        every = towards(0.0, now, quick, PROFILE_PRIOR)
        usual = towards(0.0, now, slow, 0.0)  # of all days, over the longer time
        for off in (False, True):
            apart = towards(usual, now & (weekend == off), slow, WEEKEND_PRIOR) - usual
            value = round(min(PROFILE_LIMIT, max(-PROFILE_LIMIT, every + apart)), 4)
            for day in range(7):
                if (day in WEEKEND) == off:
                    profile[day * 24 + h] = value
    return tuple(profile)


def _score(windows: _Windows, model: ThermalModel, white: np.ndarray) -> np.ndarray:
    """Return the squared, whitened miss of every window."""
    return ((windows.misses(model) @ white.T) ** 2).sum(axis=1)


def _robust(score: np.ndarray, points: int) -> np.ndarray:
    """Return weights that mute windows with events such as airing."""
    limit = 2.0 * max(points, float(np.median(score)))
    return np.minimum(1.0, limit / np.maximum(score, 1e-9))


def fit(
    samples: list[Sample],
    current: ThermalModel,
    archive: list[Day] | None = None,
    shift: int = 0,
) -> FitResult:
    """Learn the model for the present weather.

    `shift` is the number of slots the local clock is ahead of UTC; the week
    of the profile follows the local clock.

    Uses the history and the archived days with similar weather. If those
    describe the last days worse than the history alone does, the house has
    changed and they are left out.
    """
    if not samples:
        return FitResult(current, False, 0)
    rows = to_rows(samples)
    now = float(rows[-SLOTS_PER_DAY:, 2].mean())
    today = samples[-1].slot // SLOTS_PER_DAY
    first = samples[0].slot // SLOTS_PER_DAY
    old = [d for d in archive or [] if d.number < first]
    days = choose_days(old, now, today)
    recent = _fit(rows, current, shift)
    if not days:
        return recent
    rows = np.concatenate([*(d.rows.astype(float) for d in days), rows])
    both = _fit(rows, current, shift)
    if not both.accepted:
        return recent
    if (
        recent.accepted
        and recent.error is not None
        and both.error is not None
        and both.error > WORSE * recent.error
    ):
        return recent
    return replace(both, archived=len(days))


def _fit(rows: np.ndarray, current: ThermalModel, shift: int) -> FitResult:
    """Learn a model from recorded rows.

    Simulates four-hour windows and adjusts the parameters until the simulated
    temperatures match the measured ones (Gauss-Newton). The defaults act as a
    weak prior that fades as data comes in. Without enough heating in the
    history, as in summer, the current model is kept.
    """
    windows = _Windows(rows)
    count = len(windows.starts)
    heated = float(rows[:, 3].sum()) * DT
    if count < MIN_WINDOWS or heated < MIN_HEATED_H:
        return FitResult(current, False, count)
    white, _ = _noise(windows.resolution)
    points = len(white)
    # Windows overlap, so each one counts only for its new part.
    trust = np.maximum(
        0.5 ** (windows.ages / HALF_LIFE_DAYS),
        alike(windows.day_out, windows.now_out, windows.ages),
    )
    trust *= STRIDE / WINDOW
    prior = ThermalModel()
    centre = _pack(prior)

    def total(values: np.ndarray, delay: int) -> float:
        score = _score(windows, _unpack(values, delay), white)
        limit = 2.0 * points
        robust = np.where(score < limit, score, 2 * np.sqrt(score * limit) - limit)
        held = (((values - centre) / SPREAD) ** 2).sum()
        return float((trust * robust).sum() + held + ((delay - prior.delay) / 2) ** 2)

    def descend(values: np.ndarray, delay: int, rounds: int) -> tuple[float, np.ndarray]:
        cost, damping = total(values, delay), 1e-2
        for _ in range(rounds):
            miss = windows.misses(_unpack(values, delay)) @ white.T
            slopes = []
            for j in range(len(values)):
                moved = values.copy()
                moved[j] += 1e-3
                slopes.append(
                    (windows.misses(_unpack(moved, delay)) @ white.T - miss) / 1e-3
                )
            jac = np.stack(slopes, axis=-1)
            weight = trust * _robust((miss**2).sum(axis=1), points)
            normal = np.einsum("w,wpi,wpj->ij", weight, jac, jac)
            normal += np.diag(1 / SPREAD**2)
            slope = np.einsum("w,wpi,wp->i", weight, jac, miss)
            slope += (values - centre) / SPREAD**2
            improved = False
            for _ in range(5):
                move = np.linalg.solve(
                    normal + damping * np.diag(np.diag(normal)), -slope
                )
                trial = np.clip(values + np.clip(move, -0.7, 0.7), LOW, HIGH)
                trial_cost = total(trial, delay)
                if trial_cost < cost:
                    improved = cost - trial_cost > 1e-3 * cost
                    values, cost, damping = trial, trial_cost, damping / 4
                    break
                damping *= 8
            if not improved:
                break
        return cost, values

    best_delay = current.delay
    best_cost, best = descend(np.clip(_pack(current), LOW, HIGH), best_delay, 12)
    for direction in (1, -1):  # walk while a neighbouring delay fits better
        while 0 <= best_delay + direction <= MAX_DELAY:
            cost, values = descend(best, best_delay + direction, 4)
            if cost >= best_cost:
                break
            best_cost, best, best_delay = cost, values, best_delay + direction

    model = _unpack(best, best_delay)
    three_hours = 3 * 60 // SLOT_MIN // POINTS - 1
    recent = windows.ages <= 4
    error = None
    if recent.any():
        error = float(np.median(np.abs(windows.misses(model)[recent, three_hours])))
    profile = week_profile(windows, model, shift)
    return FitResult(model, bool(np.isfinite(best).all()), count, error, 0, profile)
