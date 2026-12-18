"""Working days and weekends with different habits: does a profile of the week help?

uv run --no-project --with numpy python tests/week.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import sys

from house import LEAKY, NORMAL, House, Weather
import numpy as np
from sim import Engine, thermostat_valve, wanted_setpoint

from adaptive_boiler import model as M

ZONE = timezone(timedelta(hours=9))
START = int(datetime(2026, 11, 2, tzinfo=ZONE).timestamp())  # a Monday, 00:00
SHIFT = 9 * 12
WEEKS, TARGET = 8, 22.0
CASES = [
    (spec, outdoor, seed)
    for spec in (NORMAL, LEAKY) for outdoor in (-3, 5) for seed in (3, 8, 15)
]
HABITS = ("week", "every day")
VARIANTS = {"all days alike": 1e9, "weekend apart": M.WEEKEND_PRIOR}  # its prior in days


def at_home(day: int, hour: float) -> float:
    """People are in the room in the morning and evening, at weekends all day."""
    if day % 7 < 5:
        here = 8.5 <= hour < 9.8 or 20 <= hour < 23
    else:
        here = 10 <= hour < 23
    return 3.0 + (8.0 if here else 0.0)


def run(args) -> np.ndarray:
    (spec, outdoor, seed), habits, M.WEEKEND_PRIOR = args
    people = at_home if habits == "week" else None
    house = House(spec, Weather(outdoor, seed), seed=seed, airing="random", people=people)
    engine, valve, opened = Engine(shift=SHIFT), False, 0
    miss, far = np.zeros(WEEKS * 7 * 24), np.zeros(WEEKS * 7 * 24)
    for m in range(WEEKS * 7 * 1440):
        house.tick()
        valve = thermostat_valve(house.reported, house.setpoint, 0.5, valve)
        opened += valve
        if m % 5 == 4:
            engine.step(START + m * 60, house.reported, house.t_out, opened / 5, TARGET)
            opened = 0
        if m % 360 == 359:
            engine.apply_fit(engine.learn())
        house.write(wanted_setpoint(engine.valve, house.reported, TARGET, house.setpoint,
                                    hysteresis=0.5, step=0.5, low=5, high=40))
        miss[m // 60] += abs(house.sensor - TARGET) / 60
        far[m // 60] += (abs(house.sensor - TARGET) > 0.3) / 60
    return np.stack([miss.reshape(WEEKS, 7, 24), far.reshape(WEEKS, 7, 24)])


if __name__ == "__main__":
    jobs = [(c, h, v) for h in HABITS for v in VARIANTS.values() for c in CASES]
    with ProcessPoolExecutor(8) as pool:
        results = iter(list(pool.map(run, jobs)))
    for habits in HABITS:
        print(f"habits: {habits}")
        for name in VARIANTS:
            miss, far = np.mean([next(results) for _ in CASES], axis=0)
            late, out = miss[3:], far[3:]  # the first three weeks are left out
            print(f"  {name:15} mean deviation: working days {late[:, :5].mean():.3f}"
                  f" weekend {late[:, 5:].mean():.3f} all {late.mean():.3f}")
            print(f"  {'':15} time beyond 0.3: working days {out[:, :5].mean():.1%}"
                  f" weekend {out[:, 5:].mean():.1%}")
            if "hours" in sys.argv:
                for label, days in (("working days", slice(0, 5)), ("weekend", slice(5, 7))):
                    hours = late[:, days].mean(axis=(0, 1))
                    print(f"    {label:12}", " ".join(f"{v:.2f}" for v in hours))
