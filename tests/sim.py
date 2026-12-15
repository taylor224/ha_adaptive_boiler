"""Compare the plain thermostat with the learned control on simulated houses."""

from __future__ import annotations

from pathlib import Path
from statistics import mean
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
# Load the pure modules without running the integration's HA-dependent package.
_pkg = types.ModuleType("adaptive_boiler")
_pkg.__path__ = [str(ROOT / "custom_components" / "adaptive_boiler")]
sys.modules.setdefault("adaptive_boiler", _pkg)
sys.path.insert(0, str(Path(__file__).parent))

from adaptive_boiler.controller import Engine, thermostat_valve, wanted_setpoint  # noqa: E402
from house import LEAKY, NORMAL, TIGHT, House, Weather  # noqa: E402

START = 1_700_000_100 // 300 * 300


def stats(temps, target):
    err = [t - target for t in temps]
    s = sorted(temps)
    return {
        "mae": mean(abs(e) for e in err),
        "p1": s[len(s) // 100],
        "p99": s[-len(s) // 100 - 1],
        "within": mean(abs(e) <= 0.3 for e in err),
    }


def run_plain(house, days, skip, target=22.0):
    house.write(target)
    temps = []
    for m in range(days * 1440):
        house.tick()
        if m >= skip * 1440:
            temps.append(house.sensor)
    return stats(temps, target)


def run_learned(house, days, skip, target=22.0, engine=None, targets=None, on_slot=None):
    """Drive the house exactly like the coordinator does."""
    engine = engine or Engine()
    valve, open_min, temps = False, 0, []
    for m in range(days * 1440):
        house.tick()
        if targets:
            target = targets(m)
        valve = thermostat_valve(house.reported, house.setpoint, 0.5, valve)
        open_min += valve
        if m % 5 == 4:
            engine.step(START + m * 60, house.reported, house.t_out, open_min / 5, target)
            open_min = 0
            if on_slot:
                on_slot(m, engine, house)
        if m % 360 == 359:
            engine.apply_fit(engine.learn())
        house.write(wanted_setpoint(engine.valve, house.reported, target, house.setpoint,
                                    hysteresis=0.5, step=house.step_size, low=5, high=40))
        if m >= skip * 1440:
            temps.append(house.sensor)
    return stats(temps, target), engine


if __name__ == "__main__":
    days, skip = 14, 3
    for spec in (LEAKY, NORMAL, TIGHT):
        for outdoor in (-8, 2, 10):
            for res, step in ((0.1, 0.5), (0.5, 0.5), (0.5, 1.0)):
                if res == 0.5 and outdoor != 2:
                    continue
                a = House(spec, Weather(outdoor, 7), resolution=res, step=step)
                p = run_plain(a, days, skip)
                b = House(spec, Weather(outdoor, 7), resolution=res, step=step)
                t0 = time.time()
                l, e = run_learned(b, days, skip)
                el = time.time() - t0
                md = e.model
                print(f"{spec.name:7}{outdoor:4} res{res} st{step} | plain mae {p['mae']:.2f} {p['p1']:.1f}~{p['p99']:.1f} in {p['within']:.0%} mv/d {a.moves/days:.0f}"
                      f" | learned mae {l['mae']:.2f} {l['p1']:.1f}~{l['p99']:.1f} in {l['within']:.0%} mv/d {b.moves/days:.0f} wr/d {b.writes/days:.0f}"
                      f" | loss {md.loss:.3f} gain {md.gain:.2f} bias {md.bias:.2f} lag {md.lag} dly {md.delay*5} err {e.error} | {el:.1f}s")
