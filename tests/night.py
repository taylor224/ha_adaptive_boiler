"""Room temperature by hour of the day with a lower target at night.

uv run --no-project --with numpy python tests/night.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

from house import LEAKY, NORMAL, TIGHT, House, Weather
import numpy as np
from sim import START, Engine, thermostat_valve, wanted_setpoint

from adaptive_boiler.controller import LONG_HORIZON

DAYS, SKIP = 14, 4
TARGET, NIGHT_END = 22.0, 8  # the night starts at midnight
CASES = [
    (spec, outdoor, seed)
    for spec in (LEAKY, NORMAL, TIGHT) for outdoor in (-8, 2, 10) for seed in (3, 8)
]
VARIANTS = {  # °C less at night, knows the morning ahead
    "no night": (0, True), "1 °C less": (1, True),
    "1 °C less, not planned ahead": (1, False), "2 °C less": (2, True),
}


def run(args) -> tuple[np.ndarray, float]:
    (spec, outdoor, seed), (drop, ahead) = args

    def goal(hour):
        return TARGET - drop if hour % 24 < NIGHT_END else TARGET

    house = House(spec, Weather(outdoor, seed), seed=seed, airing="random")
    engine, valve, opened = Engine(), False, 0
    hours = np.zeros(DAYS * 24)
    moves = 0
    for m in range(DAYS * 1440):
        house.tick()
        hour = (m + 1) / 60
        valve = thermostat_valve(house.reported, house.setpoint, 0.5, valve)
        opened += valve
        target = goal(hour)
        if m % 5 == 4:
            plan = target
            if drop and ahead:
                later = [goal(hour + (i + 0.5) / 12) for i in range(LONG_HORIZON)]
                plan = np.maximum(later, target)
            engine.step(START + m * 60, house.reported, house.t_out, opened / 5, plan)
            opened = 0
        if m % 360 == 359:
            engine.apply_fit(engine.learn())
        house.write(wanted_setpoint(engine.valve, house.reported, target, house.setpoint,
                                    hysteresis=0.5, step=0.5, low=5, high=40))
        hours[m // 60] += house.sensor / 60
        if m == SKIP * 1440:
            moves = house.moves
    return hours.reshape(DAYS, 24)[SKIP:], (house.moves - moves) / (DAYS - SKIP)


if __name__ == "__main__":
    jobs = [(case, variant) for variant in VARIANTS.values() for case in CASES]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, jobs))
    for i, name in enumerate(VARIANTS):
        part = results[i * len(CASES) : (i + 1) * len(CASES)]
        temps = np.concatenate([t for t, _ in part]).mean(axis=0)
        print(f"{name}: {np.mean([m for _, m in part]):.1f} moves a day")
        print("  ", " ".join(f"{h:02d}h {t:.1f}" for h, t in enumerate(temps)))
