"""Two heating years: does remembering similar weather help?

uv run --no-project --with numpy python tests/seasons.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from statistics import mean
import sys
import time

from house import LEAKY, NORMAL, House, Seasons
from sim import Engine, thermostat_valve, wanted_setpoint

from adaptive_boiler import model as M

DAY0 = 19_700  # any UTC day number far from zero
HEATING = [(273, 273 + 230), (365 + 268, 365 + 273 + 230)]  # days since 1 January
TARGET = 22.0
VARIANTS = {  # uses similar days of past years, learns the daily profile
    "three weeks": (False, False),
    "years": (True, False),
    "three weeks + profile": (False, True),
    "years + profile": (True, True),
}


def season(day: int) -> str:
    """Return the season of a day counted from 1 January of the first year."""
    doy = day % 365
    if doy >= 334 or doy < 59:
        return "winter"
    return "spring" if doy < 182 else "autumn"


def run(args) -> dict:
    spec, seed, variant, days = args
    archive, profile = VARIANTS[variant]
    M.ALIKE_WEIGHT = 0.5 if archive else 0.0
    M.PROFILE_PRIOR, M.WEEKEND_PRIOR = (2.0, 2.0) if profile else (1e9, 1e9)
    house = House(spec, Seasons(seed), seed=seed, start=22.0, airing="random")
    engine, valve, opened = Engine(), False, 0
    errors: dict[tuple[int, str], list[float]] = {}
    used, slowest = [], 0.0
    for year, (first, last) in enumerate(HEATING):
        for day in range(first, min(last, first + days)):
            total = outside = 0.0
            for minute in range(1440):
                house.minute = day * 1440 + minute
                house.tick()
                valve = thermostat_valve(house.reported, house.setpoint, 0.5, valve)
                opened += valve
                if minute % 5 == 4:
                    now = (DAY0 + day) * 86400 + minute * 60
                    engine.step(now, house.reported, house.t_out, opened / 5, TARGET)
                    opened = 0
                house.write(wanted_setpoint(
                    engine.valve, house.reported, TARGET, house.setpoint,
                    hysteresis=0.5, step=0.5, low=5, high=40))
                total += abs(house.sensor - TARGET)
                outside += house.t_out
            engine.archive_days()
            began = time.perf_counter()
            engine.apply_fit(engine.learn())
            slowest = max(slowest, time.perf_counter() - began)
            used.append(engine.archived)
            if outside / 1440 < 14:  # warmer days need no heating
                errors.setdefault((year, season(day)), []).append(total / 1440)
    return {
        "key": (spec.name, spec.reset, seed, variant),
        "mae": {k: mean(v) for k, v in errors.items()},
        "days": len(engine.archive), "used": used[-1], "slowest": slowest,
    }


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 230
    seeds = (3, 8, 15)
    cases = [
        (replace(spec, reset=0.8), seed, variant, days)
        for spec in (NORMAL, LEAKY)
        for seed in seeds
        for variant in VARIANTS
    ]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(run, cases))
    for variant in VARIANTS:
        rows = [r for r in results if r["key"][3] == variant]
        print(f"{variant:22}", end=" ")
        for key in sorted({k for r in rows for k in r["mae"]}):
            value = mean(r["mae"][key] for r in rows if key in r["mae"])
            print(f"y{key[0] + 1} {key[1]} {value:.3f}", end="  ")
        every = [e for r in rows for e in r["mae"].values()]
        print(f"all {mean(every):.3f}  slowest fit {max(r['slowest'] for r in rows):.2f}s")
