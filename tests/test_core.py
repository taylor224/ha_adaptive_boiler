"""Tests of the pure logic: python -m unittest discover -s tests"""

from __future__ import annotations

from math import isclose
import unittest

from house import LEAKY, NORMAL, TIGHT, House, Weather
from sim import START, Engine, run_learned, run_plain, thermostat_valve, wanted_setpoint

from adaptive_boiler.model import Day, Sample, ThermalModel, choose_days, fit


class Setpoint(unittest.TestCase):
    def test_forces_the_valve_and_stays_near(self):
        for step in (0.1, 0.5, 1.0):
            for t10 in range(180, 260):
                t = t10 / 10
                for was_open in (True, False):
                    for want in (True, False):
                        value = wanted_setpoint(want, t, 22.0, None, hysteresis=0.5,
                                                step=step, low=5, high=40)
                        self.assertEqual(thermostat_valve(t, value, 0.5, was_open), want)
                        self.assertTrue(isclose(value / step, round(value / step), abs_tol=1e-6))
                        # Near the target the thermostat stops by itself soon.
                        if abs(t - 22) <= 0.5:
                            self.assertLess(abs(value - t), 0.5 + step)

    def test_half_degree_thermostat_moves_half_a_degree(self):
        args = {"hysteresis": 0.5, "step": 0.5, "low": 5, "high": 40}
        self.assertEqual(wanted_setpoint(True, 22.0, 22, None, **args), 22.5)
        self.assertEqual(wanted_setpoint(False, 22.0, 22, None, **args), 21.5)

    def test_push_moves_one_more_step_and_is_kept_after(self):
        args = {"hysteresis": 0.5, "step": 0.5, "low": 5, "high": 40}
        self.assertEqual(wanted_setpoint(True, 22.0, 22, 22.5, push=1, **args), 23.0)
        self.assertEqual(wanted_setpoint(False, 22.0, 22, 21.5, push=1, **args), 21.0)
        self.assertEqual(wanted_setpoint(True, 22.0, 22, 23.0, **args), 23.0)
        self.assertEqual(wanted_setpoint(False, 22.0, 22, 21.0, **args), 21.0)

    def test_keeps_a_setpoint_that_still_works(self):
        args = {"hysteresis": 0.5, "step": 0.5, "low": 5, "high": 40}
        first = wanted_setpoint(True, 21.8, 22, None, **args)
        for t in (21.7, 21.8, 21.9, 21.6):
            self.assertEqual(wanted_setpoint(True, t, 22, first, **args), first)

    def test_respects_limits(self):
        args = {"hysteresis": 0.5, "step": 0.5, "low": 10, "high": 22}
        self.assertEqual(wanted_setpoint(True, 22, 22, None, **args), 22)
        self.assertEqual(wanted_setpoint(False, 10, 22, None, **args), 10)


class State(unittest.TestCase):
    def feed(self, engine, start, count, t=22.0):
        for i in range(count):
            engine.step(START + (start + i) * 300, t, 0.0, 0.0, 22.0)

    def test_clock_set_back(self):
        engine = Engine()
        self.feed(engine, 0, 20)
        self.feed(engine, 100_000, 1)
        self.feed(engine, 20, 10)
        slots = [s.slot for s in engine.history]
        self.assertEqual(slots, list(range(slots[0], slots[0] + 30)))

    def test_same_slot_twice(self):
        engine = Engine()
        self.feed(engine, 0, 5)
        self.feed(engine, 4, 1)
        self.assertEqual(len(engine.history), 5)

    def test_long_gap_starts_over(self):
        engine = Engine()
        self.feed(engine, 0, 50)
        self.feed(engine, 500, 1, t=15.0)
        self.assertEqual(engine.t_est, 15.0)
        self.assertEqual(engine.drift, 0.0)


def day(number, t_out, valve=0.5):
    """Return an archived day with constant weather."""
    first = number * 288
    return Day.from_samples([Sample(first + i, 22.0, t_out, valve) for i in range(288)])


class Archive(unittest.TestCase):
    def test_keeps_finished_heated_days_once(self):
        engine = Engine()
        for i in range(3 * 288 + 10):
            number = i // 288
            engine.history.append(Sample(i, 22.0, 5.0, 0.4 if number != 1 else 0.0))
        self.assertTrue(engine.archive_days())
        self.assertEqual([d.number for d in engine.archive], [0, 2])
        self.assertFalse(engine.archive_days())

    def test_round_trip(self):
        before = day(19_000, -3.2, 0.37)
        after = Day.from_list(before.as_list())
        self.assertEqual(after.number, before.number)
        self.assertLess(abs(after.rows - before.rows).max(), 0.006)

    def test_prefers_similar_weather(self):
        archive = [day(n, -5.0) for n in range(100, 130)]
        archive += [day(n, 10.0) for n in range(200, 230)]
        chosen = choose_days(archive, now=9.0, today=500)
        self.assertTrue(chosen)
        self.assertTrue(all(d.number >= 200 for d in chosen))
        chosen = choose_days(archive, now=-4.0, today=500)
        self.assertTrue(all(d.number < 200 for d in chosen))


class Learning(unittest.TestCase):
    def test_summer_keeps_the_model(self):
        model = ThermalModel(loss=0.15, gain=5.0)
        samples = [Sample(i, 26.0 + (i % 50) / 50, 28.0, 0.0) for i in range(3000)]
        result = fit(samples, model)
        self.assertFalse(result.accepted)
        self.assertEqual(result.model, model)

    def test_steadier_than_the_plain_thermostat(self):
        for spec in (LEAKY, NORMAL, TIGHT):
            for outdoor in (-8, 8):
                with self.subTest(house=spec.name, outdoor=outdoor):
                    plain = run_plain(House(spec, Weather(outdoor, 3)), 8, 2)
                    learned, engine = run_learned(House(spec, Weather(outdoor, 3)), 8, 2)
                    self.assertLess(learned["mae"], 0.65 * plain["mae"])
                    self.assertLess(learned["p99"], plain["p99"])
                    self.assertGreater(engine.fits, 10)


if __name__ == "__main__":
    unittest.main()
