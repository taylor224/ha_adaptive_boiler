"""End-to-end test inside a real Home Assistant, with simulated time.

docker run --rm -v "$PWD":/repo:ro ghcr.io/home-assistant/home-assistant:stable \
    python3 /repo/tests/ha_e2e.py
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import json
import logging
from pathlib import Path
import shutil
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))

from homeassistant import bootstrap, loader  # noqa: E402
from homeassistant.core import CoreState  # noqa: E402
from homeassistant.helpers import event as event_helper  # noqa: E402
from homeassistant.util import dt as dt_util  # noqa: E402
from house import NORMAL, House, Weather  # noqa: E402

BOILER = "climate.wall_thermostat"
ADAPTIVE = "climate.living_room"
VALVE = "binary_sensor.boiler_door"
START = 1_790_000_100 // 300 * 300.0

clock = START
time.time = lambda: clock
dt_util.utcnow = lambda: datetime.fromtimestamp(clock, UTC)
dt_util.now = lambda: dt_util.as_local(dt_util.utcnow())


# The slots are driven by live() below, not by the wall clock, and so are
# the timers.
event_helper.async_track_utc_time_change = lambda *a, **k: lambda: None
timers = []


def call_later(hass, delay, action):
    seconds = delay.total_seconds() if hasattr(delay, "total_seconds") else delay
    timer = [clock + seconds, action]
    timers.append(timer)
    return lambda: timer in timers and timers.remove(timer)


event_helper.async_call_later = call_later


class Problems(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.found = []

    def emit(self, record):
        text = record.getMessage()
        if "adaptive_boiler" in text + record.name and "not been tested" not in text:
            self.found.append(f"{record.levelname} {record.name}: {text}")


async def make(config_dir, house, platform="climate"):
    from homeassistant.core import HomeAssistant

    hass = HomeAssistant(str(config_dir))
    hass.config.config_dir = str(config_dir)
    loader.async_setup(hass)
    hass.data["fake_house"] = house
    config = {
        "homeassistant": {"unit_system": "metric", "time_zone": "Asia/Seoul"},
        platform: [{"platform": "fake_boiler"}],
    }
    assert await bootstrap.async_from_config_dict(config, hass) is hass
    hass.set_state(CoreState.running)
    hass.states.async_set(
        "sensor.outside", str(round(house.t_out, 1)),
        {"device_class": "temperature", "unit_of_measurement": "°C"},
    )
    await hass.async_block_till_done()
    return hass


async def live(hass, house, minutes, watch=None, indoor=None):
    """Advance the house and Home Assistant together, minute by minute."""
    global clock
    entry = hass.config_entries.async_entries("adaptive_boiler")[0]
    temps = []
    for _ in range(minutes):
        clock += 60
        for timer in [t for t in timers if t[0] <= clock]:
            timers.remove(timer)
            await timer[1](dt_util.utcnow())
        house.tick()
        if house.minute % 10 == 0:
            hass.states.async_set("sensor.outside", str(round(house.t_out, 1)))
        if indoor is not None and house.minute % 5 == 0:
            hass.states.async_set("sensor.room", str(round(house.sensor + indoor, 1)))
        hass.states.async_set(VALVE, "on" if house.valve else "off")
        hass.data["fake_boiler"].publish()
        await hass.async_block_till_done()
        if clock % 300 == 0:
            await entry.runtime_data._async_slot(dt_util.utcnow())
            await hass.async_block_till_done()
        temps.append(house.sensor)
        if watch:
            watch()
    return temps


async def call(hass, service, **data):
    await hass.services.async_call(
        "climate", service, {"entity_id": ADAPTIVE, **data}, blocking=True
    )
    await hass.async_block_till_done()


async def until(hass, house, hour, indoor=None):
    """Live on until a local hour of the day."""
    while dt_util.now().hour != hour or dt_util.now().minute:
        await live(hass, house, 1, indoor=indoor)


async def by_hour(hass, house, days, indoor=None):
    """Return the mean room temperature at each local hour of the day."""
    temps = {}
    for _ in range(days * 24):
        hour = dt_util.now().hour
        temps.setdefault(hour, []).extend(await live(hass, house, 60, indoor=indoor))
    return {hour: sum(t) / len(t) for hour, t in temps.items()}


async def set_options(hass, entry, **answers):
    """Go through the options dialog; return its errors."""
    options = hass.config_entries.options
    form = await options.async_init(entry.entry_id)
    done = await options.async_configure(form["flow_id"], answers)
    await hass.async_block_till_done()
    return done.get("errors")


async def night(hass, house, entry):
    """A lower target from midnight to eight."""
    base = {"boiler": BOILER, "outdoor": "sensor.outside", "hysteresis": 0.5, "min_run": 15}
    hours = {"night_start": "00:00:00", "night_end": "08:00:00"}
    errors = await set_options(hass, entry, **base, night_start="00:00:00")
    assert errors == {"base": "night_incomplete"}, errors
    errors = await set_options(hass, entry, **base, night_start="01:00:00", night_end="01:00:00")
    assert errors == {"base": "night_empty"}, errors
    assert not await set_options(hass, entry, **base, **hours, night_drop=1)

    def shown():
        attributes = hass.states.get(ADAPTIVE).attributes
        return attributes["temperature"], attributes["night"], attributes["day_target"]

    await until(hass, house, 12)
    assert shown() == (22, False, 22), shown()
    await live(hass, house, 1440)
    mean = await by_hour(hass, house, 4)
    print("night 00-08, 1 °C less:", " ".join(f"{h:02d}h {mean[h]:.1f}" for h in sorted(mean)))
    assert mean[23] > 21.7 and min(mean[h] for h in range(8)) < 21.35
    evening = sum(mean[h] for h in range(17, 24)) / 7  # after the sun
    assert mean[9] > 21.6 and abs(evening - 22) < 0.25, evening
    values = entry.runtime_data.deviations
    assert None in values and sum(v is not None for v in values) > 144
    deviation = float(hass.states.get("sensor.living_room_average_deviation_24_hours").state)
    print(f"deviation shown with a night: {deviation:.2f}")
    assert deviation < 0.45  # mostly the afternoon sun; 0.39 to 0.40 in this house

    # A change at night counts until the morning, also after a reload.
    await until(hass, house, 0)
    await live(hass, house, 5)
    assert shown() == (21, True, 22), shown()
    expected = hass.states.get("sensor.living_room_expected_temperature_in_1_hour").state
    assert 20.5 < float(expected) < 22.5, expected
    await call(hass, "set_temperature", temperature=21.5)
    assert shown() == (21.5, True, 22), shown()
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert shown() == (21.5, True, 22), shown()
    await until(hass, house, 7)
    assert shown() == (21.5, True, 22), shown()
    await until(hass, house, 8)
    assert shown() == (22, False, 22), shown()
    await call(hass, "set_temperature", temperature=22.5)
    assert shown() == (22.5, False, 22.5), shown()
    await call(hass, "set_temperature", temperature=22)

    # The plain mode just sends the target; unloading returns the usual one.
    await call(hass, "set_preset_mode", preset_mode="basic")
    assert house.setpoint == 22.0
    await until(hass, house, 0)
    await live(hass, house, 5)
    assert shown() == (21, True, 22) and house.setpoint == 21.0, (shown(), house.setpoint)
    await hass.config_entries.async_unload(entry.entry_id)
    assert house.setpoint == 22.0, house.setpoint
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    await call(hass, "set_preset_mode", preset_mode="smart")
    assert not await set_options(hass, entry, **base)
    assert "night" not in hass.states.get(ADAPTIVE).attributes
    await live(hass, house, 1440)
    print("night ok")


def prepare():
    config_dir = Path(tempfile.mkdtemp())
    shutil.copytree(REPO / "custom_components", config_dir / "custom_components")
    shutil.copytree(REPO / "tests/fake_boiler", config_dir / "custom_components/fake_boiler")
    return config_dir


async def switch_boiler():
    """A boiler with a switch and a temperature sensor but no setpoint."""
    switch, sensor = "switch.boiler", "sensor.room"
    config_dir = prepare()
    house = House(NORMAL, Weather(0, 5))
    house.write(24.0)  # set by hand on the wall, two degrees above the target
    hass = await make(config_dir, house, "switch")
    hass.states.async_set(sensor, "21.0", {"device_class": "temperature"})
    flows = hass.config_entries.flow
    form = await flows.async_init("adaptive_boiler", context={"source": "user"})
    answers = {
        "name": "Living room", "boiler": switch, "outdoor": "sensor.outside",
        "hysteresis": 0.5, "min_run": 15,
    }
    again = await flows.async_configure(form["flow_id"], answers)
    assert again["errors"] == {"base": "indoor_required"}, again
    done = await flows.async_configure(form["flow_id"], {**answers, "indoor": sensor, "valve": VALVE})
    assert done["type"] == "create_entry", done
    await hass.async_block_till_done()
    entry = hass.config_entries.async_entries("adaptive_boiler")[0]
    data = entry.runtime_data
    assert hass.states.get(ADAPTIVE).attributes["temperature"] == 22.0

    await live(hass, house, 2 * 1440, indoor=0.0)
    temps = await live(hass, house, 4 * 1440, indoor=0.0)
    mae = sum(abs(t - 22) for t in temps) / len(temps)
    calls = len(hass.data["fake_boiler"].calls)
    print(f"switch: mean deviation {mae:.2f}, {calls / 6:.0f} switchings a day")
    assert mae < 0.35 and data.engine.fits > 10

    await call(hass, "set_preset_mode", preset_mode="basic")
    temps = await live(hass, house, 1440, indoor=0.0)
    assert 20.5 < min(temps[300:]) and max(temps[300:]) < 24.5
    await call(hass, "set_preset_mode", preset_mode="smart")

    # A lower target at night works for a switch, too.
    base = {"boiler": switch, "outdoor": "sensor.outside", "indoor": sensor,
            "valve": VALVE, "hysteresis": 0.5, "min_run": 15}
    assert not await set_options(
        hass, entry, **base, night_start="22:00:00", night_end="06:00:00", night_drop=2
    )
    await live(hass, house, 1440, indoor=0.0)
    mean = await by_hour(hass, house, 2, indoor=0.0)
    print("switch, night 22-06, 2 °C less:", " ".join(f"{h:02d}h {mean[h]:.1f}" for h in sorted(mean)))
    assert mean[21] > 21.6 and min(mean[h] for h in range(6)) < 20.9
    assert not await set_options(hass, entry, **base)
    data = entry.runtime_data
    await live(hass, house, 1440, indoor=0.0)

    # Off means off, also when Home Assistant stops.
    await call(hass, "turn_off")
    assert not house.power
    await live(hass, house, 120, indoor=0.0)
    assert not house.power and hass.states.get(ADAPTIVE).state == "off"
    await call(hass, "turn_on")
    await live(hass, house, 1440, indoor=0.0)

    # Without a temperature the boiler's own thermostat takes over.
    house.write(19.0)  # wall setpoint too low: switched on, valve still closed
    await call(hass, "set_temperature", temperature=24)
    await live(hass, house, 30, indoor=0.0)
    assert house.power and not house.valve and not data.valve
    hass.states.async_set(sensor, "unavailable")
    await live(hass, house, 5)
    assert house.power  # a short outage changes nothing
    house.write(24.0)
    await call(hass, "set_temperature", temperature=20)
    await live(hass, house, 60, indoor=0.0)
    assert not house.power
    hass.states.async_set(sensor, "unavailable")
    await live(hass, house, 10)
    assert not house.power  # a short outage changes nothing
    await live(hass, house, 10)
    assert house.power
    temps = await live(hass, house, 1440)
    print(f"switch, sensor gone: {min(temps[600:]):.1f} to {max(temps):.1f}")
    assert house.power and min(temps[600:]) > 22.5 and max(temps) < 26
    await call(hass, "set_temperature", temperature=22)
    await live(hass, house, 2 * 1440, indoor=0.0)
    temps = await live(hass, house, 1440, indoor=0.0)
    assert sum(abs(t - 22) for t in temps) / len(temps) < 0.4

    house.power = False
    hass.data["fake_boiler"].publish()
    await hass.async_stop(force=True)
    assert house.power  # handed back to the boiler's thermostat
    print("switch boiler ok")


async def coarse_display(mode, escalate, indoor=False, seed=5, same=None):
    """The thermostat decides on 0.1 °C but reports 0.5 °C steps."""
    config_dir = prepare()
    house = House(NORMAL, Weather(0, seed), seed=seed)
    house.write(22.0)
    house.shown_as = (0.5, mode)
    hass = await make(config_dir, house)
    hass.data["fake_boiler"].reports = "real"
    flows = hass.config_entries.flow
    form = await flows.async_init("adaptive_boiler", context={"source": "user"})
    if indoor:
        hass.states.async_set("sensor.room", str(round(house.sensor, 1)),
                              {"device_class": "temperature"})
    await flows.async_configure(form["flow_id"], {
        "name": "Living room", "boiler": BOILER, "outdoor": "sensor.outside",
        "hysteresis": 0.5, "min_run": 15, **({"indoor": "sensor.room"} if indoor else {}),
    })
    await hass.async_block_till_done()
    data = hass.config_entries.async_entries("adaptive_boiler")[0].runtime_data
    module = sys.modules["custom_components.adaptive_boiler.coordinator"]
    module.ESCALATE_SEC = 180 if escalate else 10**9
    if same is not None:
        module.SAME_SENSOR = same
    behind = 0

    def check():
        nonlocal behind
        behind += data.engine.valve != house.valve

    room = 0.0 if indoor else None
    await live(hass, house, 2 * 1440, indoor=room)
    behind = 0
    temps = await live(hass, house, 4 * 1440, check, indoor=room)
    await hass.async_stop(force=True)
    mae = sum(abs(t - 22) for t in temps) / len(temps)
    return mae, behind / 4, max(temps), min(temps)


async def main():
    global clock
    problems = Problems()
    logging.getLogger().addHandler(problems)
    mae, behind, _, _ = await coarse_display("floor", escalate=True)
    print(f"0.5 °C display: mean deviation {mae:.2f}, valve behind {behind:.0f} min/day")
    assert mae < 0.33 and behind < 45
    await switch_boiler()
    config_dir = prepare()

    house = House(NORMAL, Weather(0, 5))
    house.write(22.0)
    hass = await make(config_dir, house)
    flows = hass.config_entries.flow

    # Setup dialog
    form = await flows.async_init("adaptive_boiler", context={"source": "user"})
    assert form["type"] == "form", form
    answers = {
        "name": "Living room", "boiler": BOILER, "outdoor": "sensor.outside",
        "hysteresis": 0.5, "min_run": 15,
    }
    done = await flows.async_configure(form["flow_id"], answers)
    assert done["type"] == "create_entry", done
    await hass.async_block_till_done()
    form = await flows.async_init("adaptive_boiler", context={"source": "user"})
    again = await flows.async_configure(form["flow_id"], {**answers, "name": "x"})
    assert again["errors"] == {"base": "already_used"}, again
    again = await flows.async_configure(form["flow_id"], {**answers, "boiler": ADAPTIVE})
    assert again["errors"] == {"base": "own_entity"}, again
    print("setup dialog ok")

    entry = hass.config_entries.async_entries("adaptive_boiler")[0]
    data = entry.runtime_data
    state = hass.states.get(ADAPTIVE)
    print(state.state, dict(state.attributes))
    assert state.attributes["temperature"] == 22.0  # taken over from the boiler
    names = sorted(s.entity_id for s in hass.states.async_all("sensor"))
    assert len(names) == 8, names

    # The derived valve state must match the real one. The simulated valve
    # follows a new setpoint one minute later, so only longer ones count. A
    # reading that moves by 0.1 °C in that minute delays it once more.
    wrong = streak = 0

    def check():
        nonlocal wrong, streak
        streak = streak + 1 if data.valve != house.valve else 0
        wrong += streak > 1

    await live(hass, house, 2 * 1440, check)
    temps = await live(hass, house, 4 * 1440, check)
    mae = sum(abs(t - 22) for t in temps) / len(temps)
    print(f"6 days: mean deviation {mae:.2f}, valve mismatch {wrong} min, "
          f"writes {len(hass.data['fake_boiler'].calls)}, fits {data.engine.fits}")
    assert mae < 0.35 and wrong <= 5 and data.engine.fits > 10
    for name in names:
        print("  ", name, hass.states.get(name).state)
    print("  ", dict(hass.states.get("sensor.living_room_last_learned").attributes)
          if "sensor.living_room_last_learned" in names else "")

    # A thermostat that switches earlier than configured. Only the action it
    # reports can tell, but not if it always claims to be heating.
    assert data.valve_source == "calculated"
    await call(hass, "set_preset_mode", preset_mode="basic")
    house.band = 0.2
    missed = {}
    for reports in (None, "always", "real"):
        hass.data["fake_boiler"].reports = reports
        await live(hass, house, 720)
        wrong = streak = 0
        await live(hass, house, 1440, check)
        missed[reports] = wrong
        source = hass.states.get(ADAPTIVE).attributes["valve_source"]
        assert source == ("hvac_action" if reports == "real" else "calculated")
    print("minutes with a wrong valve state:", missed)
    assert missed["real"] == 0 and missed[None] > 60 and missed["always"] > 60
    house.band = 0.5
    await call(hass, "set_preset_mode", preset_mode="smart")
    await live(hass, house, 1440)

    # Target change, plain mode, off and on
    await call(hass, "set_temperature", temperature=20)
    temps = (await live(hass, house, 1440))[720:]
    mae = sum(abs(t - 20) for t in temps) / len(temps)
    assert mae < 0.4, mae
    await call(hass, "set_preset_mode", preset_mode="basic")
    assert house.setpoint == 20.0
    await live(hass, house, 60)
    assert house.setpoint == 20.0
    await call(hass, "set_preset_mode", preset_mode="smart")
    await call(hass, "set_hvac_mode", hvac_mode="off")
    assert hass.states.get(BOILER).state == "off"
    assert hass.states.get(ADAPTIVE).state == "off"
    calls = len(hass.data["fake_boiler"].calls)
    await live(hass, house, 30)
    assert len(hass.data["fake_boiler"].calls) == calls  # leaves it alone
    await call(hass, "turn_on")
    assert hass.states.get(BOILER).state == "heat"
    await call(hass, "set_temperature", temperature=22)
    print("target, plain mode, off/on ok")

    # A dead thermostat must not break anything.
    hass.states.async_set(BOILER, "unavailable")
    await hass.async_block_till_done()
    assert hass.states.get(ADAPTIVE).state == "unavailable"
    await data._async_slot(dt_util.utcnow())
    await live(hass, house, 600)
    assert hass.states.get(ADAPTIVE).state == "heat"
    print("thermostat outage ok")

    # Options dialog reloads and keeps what was learned.
    model, samples = data.engine.model, len(data.engine.history)
    options = hass.config_entries.options
    form = await options.async_init(entry.entry_id)
    done = await options.async_configure(
        form["flow_id"],
        {"boiler": BOILER, "outdoor": "sensor.outside", "hysteresis": 0.5, "min_run": 20},
    )
    assert done["type"] == "create_entry", done
    await hass.async_block_till_done()
    data = entry.runtime_data
    assert data.engine.min_run == 4
    assert data.engine.model == model and len(data.engine.history) == samples
    assert data.target == 22
    print("options and reload ok")
    await night(hass, house, entry)

    # A room sensor that reads 1.5 °C less than the thermostat, then freezes.
    hass.states.async_set("sensor.room", str(round(house.sensor - 1.5, 1)),
                          {"device_class": "temperature"})
    form = await options.async_init(entry.entry_id)
    done = await options.async_configure(
        form["flow_id"],
        {"boiler": BOILER, "outdoor": "sensor.outside", "indoor": "sensor.room",
         "hysteresis": 0.5, "min_run": 15},
    )
    assert done["type"] == "create_entry", done
    await hass.async_block_till_done()
    data = entry.runtime_data
    await call(hass, "set_temperature", temperature=21)
    await live(hass, house, 1440, indoor=-1.5)
    temps = await live(hass, house, 2 * 1440, indoor=-1.5)
    mae = sum(abs(t - 22.5) for t in temps) / len(temps)
    print(f"room sensor: mean deviation {mae:.2f}, offset {data.offset:.2f}")
    assert mae < 0.35 and abs(data.offset - 1.5) < 0.15
    hass.states.async_set("sensor.room", "19.0")  # frozen: would heat for ever
    temps = await live(hass, house, 2 * 1440)
    mae = sum(abs(t - 22.5) for t in temps[720:]) / len(temps[720:])
    print(f"frozen room sensor: max {max(temps):.1f}, later deviation {mae:.2f}")
    assert max(temps) < 22.5 + 3 and mae < 0.4
    form = await options.async_init(entry.entry_id)
    await options.async_configure(
        form["flow_id"],
        {"boiler": BOILER, "outdoor": "sensor.outside", "hysteresis": 0.5, "min_run": 15},
    )
    await hass.async_block_till_done()
    data = entry.runtime_data
    assert data.offset == 0.0
    await call(hass, "set_temperature", temperature=22)

    # The reset button forgets what was learned and learning starts over.
    button = next(
        s.entity_id for s in hass.states.async_all("button")
        if s.entity_id.startswith("button.living_room")
    )
    archive = config_dir / ".storage" / f"adaptive_boiler.{entry.entry_id}.archive"
    assert data.engine.fits > 0 and data.engine.history
    assert len(data.engine.archive) > 5
    assert len(json.loads(archive.read_text())["data"]["days"]) == len(data.engine.archive)
    await hass.services.async_call(
        "button", "press", {"entity_id": button}, blocking=True
    )
    await hass.async_block_till_done()
    assert data.engine.fits == 0 and not data.engine.history
    assert not data.engine.archive and not archive.exists()
    assert not any(data.engine.profile)
    assert data.engine.model == type(data.engine.model)() and not data.deviations
    saved = json.loads(
        (config_dir / ".storage" / f"adaptive_boiler.{entry.entry_id}").read_text()
    )
    assert saved["data"]["slot"] == [] and saved["data"]["fits"] == 0
    assert data.target == 22 and hass.states.get(ADAPTIVE).state == "heat"
    temps = await live(hass, house, 2 * 1440)
    mae = sum(abs(t - 22) for t in temps[1440:]) / 1440
    print(f"after reset: {data.engine.fits} fits, second day deviation {mae:.2f}")
    assert data.engine.fits > 3 and mae < 0.4

    # Shutdown returns the thermostat to the target, a restart continues.
    await live(hass, house, 300)
    learned = hass.states.get("sensor.living_room_last_learned").attributes
    today = dt_util.now().weekday() * 24
    week = data.engine.profile
    assert learned["pattern_today"] == [round(v, 2) for v in week[today : today + 24]]
    await hass.async_stop(force=True)
    assert house.setpoint == 22.0, house.setpoint
    profile = data.engine.profile
    assert any(profile) and len(profile) == 7 * 24 and data.engine.shift == 9 * 12
    fits, days = data.engine.fits, [d.number for d in data.engine.archive]
    assert days and archive.exists()
    assert data.valve_source == "hvac_action"
    store = config_dir / ".storage" / f"adaptive_boiler.{entry.entry_id}"
    saved = json.loads(store.read_text())
    assert saved["data"]["actions"] == ["heating", "idle"]
    del saved["data"]["actions"], saved["data"]["boiler"]  # as saved by 1.1.0
    assert saved["data"]["profile"] == list(profile)
    # Until 1.5.0 the profile had one value for each hour of the UTC day.
    saved["data"]["profile"] = old = [round(0.01 * h, 2) for h in range(24)]
    store.write_text(json.dumps(saved))
    clock += 120
    hass = await make(config_dir, house)
    data = hass.config_entries.async_entries("adaptive_boiler")[0].runtime_data
    assert data.engine.fits == fits and data.target == 22
    assert [d.number for d in data.engine.archive][: len(days)] == days
    assert len(data.engine.profile) == 7 * 24
    for day in (0, 5):  # 09:00 in Seoul is 00:00 UTC
        assert data.engine.profile[day * 24 + 9] == old[0]
        assert data.engine.profile[day * 24 + 8] == old[23]
    temps = await live(hass, house, 2 * 1440)
    mae = sum(abs(t - 22) for t in temps) / len(temps)
    print(f"after restart: mean deviation {mae:.2f}")
    assert mae < 0.35

    # Removal deletes the learned data and hands the thermostat back.
    entry = hass.config_entries.async_entries("adaptive_boiler")[0]
    store = config_dir / ".storage" / f"adaptive_boiler.{entry.entry_id}"
    assert store.exists()
    print("store size", store.stat().st_size)
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()
    assert not store.exists() and house.setpoint == 22.0
    assert not archive.exists()
    print("removal ok")
    await hass.async_stop(force=True)
    print("log problems:", problems.found)
    assert not problems.found


asyncio.run(main())
