"""A simulated house that is deliberately richer than the learned model.

Three heat stores (floor, air, walls), wind-dependent draughts, sun, people,
airing, a slow and rounded thermostat sensor, and a thermostat that only
understands a setpoint and switches its valve at ±0.5 °C. Values are per m².
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin
import random


@dataclass
class HouseSpec:
    name: str
    floor_c: float = 25.0  # Wh/K
    air_c: float = 10.0
    wall_c: float = 40.0
    wall_out: float = 0.8  # W/K
    draught: float = 0.6  # W/K, grows with wind
    pipe: float = 5.0  # W/K between water and floor
    water: float = 55.0
    sun: float = 25.0  # W at noon, clear sky
    reset: float = 0.0  # K the water cools per K of warmer weather


LEAKY = HouseSpec("leaky", wall_c=25, wall_out=1.3, draught=1.4)
NORMAL = HouseSpec("normal")
TIGHT = HouseSpec("tight", wall_c=55, wall_out=0.45, draught=0.25, floor_c=32)


class Weather:
    def __init__(self, mean: float, seed: int, swing: float = 4.5) -> None:
        self.mean, self.swing = mean, swing
        self.rng = random.Random(seed)
        self.offset = self.wind = 0.0
        self.cloud = 0.5

    def step(self, hour: float, dt_h: float) -> tuple[float, float, float]:
        g = self.rng.gauss
        s = dt_h**0.5
        self.offset += -self.offset * dt_h / 36 + 0.55 * s * g(0, 1)
        self.wind += (2.5 - self.wind) * dt_h / 6 + 0.8 * s * g(0, 1)
        self.wind = max(0.0, self.wind)
        self.cloud = min(1, max(0, self.cloud + (0.5 - self.cloud) * dt_h / 8 + 0.2 * s * g(0, 1)))
        day = hour % 24
        t = self.mean + self.offset - self.swing * cos(2 * pi * (day - 3) / 24)
        sun = max(0.0, sin(pi * (day - 7.5) / 10)) * (1 - 0.8 * self.cloud) if 7.5 < day < 17.5 else 0
        return t, self.wind, sun


class Seasons(Weather):
    """A year like in Seoul: -2 °C in January, 26 °C in late July."""

    def __init__(self, seed: int) -> None:
        super().__init__(12.0, seed)

    def step(self, hour: float, dt_h: float) -> tuple[float, float, float]:
        year = 2 * pi * (hour / 24 - 207) / 365
        self.mean = 12.0 + 14.0 * cos(year)
        t, wind, _ = super().step(hour, dt_h)
        half = 6.0 + 1.3 * cos(year + 2 * pi * 35 / 365)  # half the day length
        day = hour % 24
        light = cos(pi / 2 * (day - 12.5) / half) if abs(day - 12.5) < half else 0.0
        return t, wind, light * (1 - 0.8 * self.cloud)


class House:
    """One-minute simulation including the wall thermostat."""

    def __init__(self, spec: HouseSpec, weather: Weather, *, start=21.0,
                 resolution=0.1, step=0.5, seed=1, airing=True, people=None) -> None:
        self.spec, self.weather = spec, weather
        self.air, self.floor, self.wall = start, start + 3, start - 3
        self.sensor = start
        self.resolution, self.step_size = resolution, step
        self.setpoint = 22.0
        self.valve = False
        self.power = True
        self.band = 0.5
        # What Home Assistant sees, when it is coarser than what the
        # thermostat decides on: (step, "round" or "floor").
        self.shown_as = None
        self.actuator = 0.0
        self.minute = 0
        self.t_out = self.t_out_mean = weather.mean
        self.rng = random.Random(seed)
        self.airing = airing
        self.people = people  # W for (day since the start, hour of the day)
        self.airs_at = 10.0
        self.writes = self.moves = 0
        self.reported = self._report()

    def _report(self) -> float:
        noisy = self.sensor + self.rng.gauss(0, 0.02)
        return round(round(noisy / self.resolution) * self.resolution, 3)

    @property
    def shown(self) -> float:
        if self.shown_as is None:
            return self.reported
        step, mode = self.shown_as
        units = self.reported / step
        units = int(units + 1e-6) if mode == "floor" else round(units)
        return round(units * step, 3)

    def write(self, setpoint: float) -> None:
        assert abs(setpoint / self.step_size - round(setpoint / self.step_size)) < 1e-6
        if setpoint != self.setpoint:
            self.setpoint = setpoint
            self.writes += 1

    def tick(self) -> None:
        s, dt = self.spec, 1 / 60
        hour = self.minute / 60
        self.t_out, wind, sun = self.weather.step(hour, dt)
        self.t_out_mean += (self.t_out - self.t_out_mean) * dt / 24
        water = s.water - s.reset * self.t_out_mean
        day = hour % 24
        if self.people:
            people = self.people(int(hour // 24), day)
        else:
            people = 3.0 + (4.0 if 18 <= day < 19 or 7 <= day < 7.7 else 0)
        draught = s.draught * (0.6 + 0.16 * wind)
        if day == 0:
            self.airs_at = self.rng.uniform(8, 21) if self.airing == "random" else 10
        if self.airing and self.airs_at <= day < self.airs_at + 0.17:
            draught += 8
        self.actuator += (float(self.valve) - self.actuator) * dt / (4 / 60)
        heating = self.actuator * s.pipe * max(0, water - self.floor)
        up = 9.0 * (self.floor - self.air)
        to_wall = 12.0 * (self.air - self.wall)
        self.floor += dt * (heating - up - 0.4 * (self.floor - 18) + 0.5 * s.sun * sun) / s.floor_c
        self.air += dt * (up - to_wall - draught * (self.air - self.t_out) + people + 0.5 * s.sun * sun) / s.air_c
        self.wall += dt * (to_wall - s.wall_out * (self.wall - self.t_out)) / s.wall_c
        self.sensor += (self.air - self.sensor) * dt / (10 / 60)
        self.reported = self._report()
        before = self.valve
        if not self.power:
            self.valve = False
        elif self.reported <= self.setpoint - self.band + 1e-6:
            self.valve = True
        elif self.reported >= self.setpoint + self.band - 1e-6:
            self.valve = False
        self.moves += before != self.valve
        self.minute += 1
