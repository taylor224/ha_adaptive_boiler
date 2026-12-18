"""Tests of the pure logic: python -m unittest discover -s tests"""

from __future__ import annotations

from datetime import datetime, time
from math import isclose
import unittest
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
from house import LEAKY, NORMAL, TIGHT, House, Weather
from sim import START, Engine, run_learned, run_plain, thermostat_valve, wanted_setpoint

from adaptive_boiler.controller import LONG_HORIZON
from adaptive_boiler import model as M
from adaptive_boiler.model import (
    DT,
    FLAT,
    Day,
    Sample,
    ThermalModel,
    as_week,
    choose_days,
    fit,
    week_hour,
)
from adaptive_boiler.night import Night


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


class Nights(unittest.TestCase):
    def test_period(self):
        zone = ZoneInfo("Asia/Seoul")
        for start, end, inside, outside in (
            (0, 8, (0, 7), (8, 23)), (23, 7, (23, 0, 6), (7, 22))
        ):
            night = Night(time(start), time(end), 1.0)
            for hour in inside:
                now = datetime(2026, 12, 17, hour, 0, tzinfo=zone)
                self.assertTrue(night.covers(now))
                ends = night.ends_after(now)
                self.assertEqual(ends.hour, end)
                self.assertTrue(0 < (ends - now).total_seconds() <= 8 * 3600)
            for hour in outside:
                now = datetime(2026, 12, 17, hour, 59, tzinfo=zone)
                self.assertFalse(night.covers(now))

    def test_plans_ahead_of_the_morning(self):
        """Knowing the rise, the room is warmer when the night ends."""
        model = ThermalModel(gain=3.2, mass=2.0, lag=2.4, mass_lag=2.2, delay=0)

        def goal(hour):
            return 25.0 if hour % 24 < 8 else 26.0

        def simulate(ahead):
            engine = Engine(min_run=2, model=model)
            room, walls, heat, valve = 26.0, 26.0, model.steady_duty(26, 2), False
            temps = []
            for slot in range(4 * 288):
                hour = slot * DT
                room += DT * model.rate(room, 2.0, heat, walls)
                walls += model.mass_k * (room - walls)
                heat += model.heat_k * (valve - heat)
                now = goal(hour + DT)
                later = [goal(hour + DT * (i + 1.5)) for i in range(LONG_HORIZON)]
                target = np.maximum(later, now) if ahead else now
                valve = engine.step(START + slot * 300, room, 2.0, float(valve), target)
                temps.append(room)
            return np.array(temps[288:]).reshape(3, 288).mean(axis=0)

        seen, blind = simulate(True), simulate(False)
        eight, midnight = 8 * 12, 23 * 12 + 11
        self.assertGreater(seen[eight], blind[eight] + 0.3)
        self.assertGreater(seen[eight + 12], 25.6)
        self.assertGreater(seen[midnight], 25.75)  # no cooling before the night
        self.assertLess(seen[:eight].min(), 25.2)


SEOUL = ZoneInfo("Asia/Seoul")
SHIFT = 9 * 12  # slots Seoul is ahead of UTC
MONDAY = int(datetime(2026, 11, 2, tzinfo=SEOUL).timestamp()) // 300
SATURDAY, WEDNESDAY = 5 * 24, 2 * 24


def recorded(days, extra, first=0):
    """Return samples of a room that follows a model, plus `extra(day, hour)` °C/h."""
    model = ThermalModel(gain=3.2, mass=2.0, lag=2.4, mass_lag=2.2, delay=0)
    room = walls = 22.0
    heat, valve, samples = model.steady_duty(22, 2), False, []
    for slot in range(first * 288, (first + days) * 288):
        hour = slot % 288 * DT
        room += DT * (model.rate(room, 2.0, heat, walls) + extra(slot // 288, hour))
        walls += model.mass_k * (room - walls)
        heat += model.heat_k * (valve - heat)
        valve = thermostat_valve(room, 22.0, 0.3, valve)
        samples.append(Sample(MONDAY + slot, round(room, 2), 2.0, float(valve)))
    return samples


class Weeks(unittest.TestCase):
    def test_hour_of_the_local_week(self):
        self.assertEqual(week_hour(0, 0), 3 * 24)  # 1 January 1970 was a Thursday
        self.assertEqual(week_hour(MONDAY, SHIFT), 0)
        night = datetime(2026, 12, 19, 0, 30, tzinfo=SEOUL).timestamp() / 300
        self.assertEqual(week_hour(night, SHIFT), SATURDAY + 0.5)
        self.assertEqual(week_hour(night, 0), SATURDAY - 9 + 0.5)  # still Friday in UTC

    def test_profile_of_the_utc_day_becomes_one_of_the_local_week(self):
        old = tuple(float(h) for h in range(24))
        new = as_week(old, SHIFT)
        self.assertEqual(len(new), 7 * 24)
        for start in (0, SATURDAY):
            self.assertEqual(new[start + 9], old[0])  # 09:00 in Seoul is 00:00 UTC
            self.assertEqual(new[start], old[15])
        self.assertEqual(as_week(old, 66)[0], 18.5)  # India is 5 h 30 min ahead
        self.assertEqual(as_week(new, SHIFT), new)
        self.assertEqual(as_week((), SHIFT), FLAT)

    def test_weekend_is_learned_apart(self):
        """People at home at the weekend warm the room from 10 to 16 h."""

        def people(day, hour):
            return 0.4 if day % 7 >= 5 and 10 <= hour < 16 else 0.0

        samples = recorded(28, people)
        profile = fit(samples, ThermalModel(), None, SHIFT).profile
        noon = [profile[day * 24 + 12] for day in range(7)]
        self.assertGreater(min(noon[5:]), 0.2)
        self.assertLess(max(abs(v) for v in noon[:5]), 0.08)
        self.assertLess(abs(profile[SATURDAY + 3]), 0.08)
        with mock.patch.object(M, "WEEKEND_PRIOR", 1e9):
            alike = fit(samples, ThermalModel(), None, SHIFT).profile
        self.assertEqual(alike[:24], alike[SATURDAY : SATURDAY + 24])
        self.assertLess(alike[SATURDAY + 12], 0.1)

    def test_single_weekday_is_not_learned_apart(self):
        """One day a week is too little to tell a habit from a single event."""

        def people(day, hour):
            return 0.4 if day % 7 == 2 and 13 <= hour < 17 else 0.0

        profile = fit(recorded(28, people), ThermalModel(), None, SHIFT).profile
        self.assertEqual(profile[WEDNESDAY : WEDNESDAY + 24], profile[:24])
        self.assertLess(abs(profile[WEDNESDAY + 15] - profile[SATURDAY + 15]), 0.08)

    def test_first_weekend_follows_the_days_before(self):
        """Without a weekend on record, Saturday counts as the days so far."""

        def sun(day, hour):
            return 0.4 if 10 <= hour < 16 else 0.0

        profile = fit(recorded(5, sun), ThermalModel(), None, SHIFT).profile
        self.assertGreater(profile[SATURDAY + 12], 0.1)
        self.assertEqual(profile[SATURDAY : SATURDAY + 24], profile[6 * 24 :])

    def test_planner_reads_the_present_weekday(self):
        profile = [0.0] * (7 * 24)
        profile[SATURDAY + 12] = 1.0
        engine = Engine(profile=tuple(profile), shift=SHIFT)
        for day, expected in ((5, 1.0), (4, 0.0), (6, 0.0)):
            slot = MONDAY + day * 288 + 12 * 12 + 5  # 12:25 to 12:30
            engine.history = [Sample(slot, 22.0, 2.0, 0.0)]
            # Half an hour later the next value counts as much, so nearly all of it.
            self.assertAlmostEqual(float(engine._expected(0, 1)[0]), expected, delta=0.05)
            self.assertEqual(engine.pattern()[12], expected)
        engine.shift = 0  # in UTC it is 03:30
        self.assertEqual(float(engine._expected(0, 1)[0]), 0.0)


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
