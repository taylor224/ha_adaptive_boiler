"""Connects the control engine to Home Assistant."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
import logging
from typing import Any

import numpy as np

from homeassistant.components.climate import (
    ATTR_CURRENT_TEMPERATURE,
    ATTR_HVAC_ACTION,
    ATTR_HVAC_MODE,
    ATTR_HVAC_MODES,
    ATTR_MAX_TEMP,
    ATTR_MIN_TEMP,
    ATTR_TARGET_TEMP_STEP,
    SERVICE_SET_HVAC_MODE,
    SERVICE_SET_TEMPERATURE,
    HVACAction,
    HVACMode,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    ATTR_ENTITY_ID,
    ATTR_TEMPERATURE,
    SERVICE_TURN_OFF,
    SERVICE_TURN_ON,
    STATE_OFF,
    STATE_ON,
    STATE_OPEN,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
)
from homeassistant.core import Event, HassJob, HomeAssistant, State, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.event import (
    async_call_later,
    async_track_state_change_event,
    async_track_utc_time_change,
)
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

from .const import (
    CONF_BOILER,
    CONF_HYSTERESIS,
    CONF_INDOOR,
    CONF_MIN_RUN,
    CONF_NIGHT_DROP,
    CONF_NIGHT_END,
    CONF_NIGHT_START,
    CONF_OUTDOOR,
    CONF_STEP,
    CONF_VALVE,
    DEFAULT_HYSTERESIS,
    DEFAULT_MIN_RUN,
    DEFAULT_NIGHT_DROP,
    DEFAULT_STEP,
    DEFAULT_TARGET,
    DOMAIN,
    PRESET_SMART,
    SWITCH_DOMAINS,
)
from .controller import (
    LONG_HORIZON,
    SAFETY_BAND,
    Engine,
    thermostat_valve,
    wanted_setpoint,
)
from .model import (
    SLOT_MIN,
    SLOT_SEC,
    SLOTS_PER_DAY,
    Day,
    Sample,
    ThermalModel,
    as_week,
    fit,
)
from .night import Night

_LOGGER = logging.getLogger(__name__)

LEARN_EVERY = 6 * 60 // SLOT_MIN  # slots
SAVE_EVERY = 60 // SLOT_MIN  # slots
RESEND_SEC = 60  # time the boiler gets to report a new setpoint
ESCALATE_SEC = 180  # time the valve gets to follow before the setpoint moves on
HARD_AFTER = 2  # switchings in a row that needed a push before pushing at once
RETRY_EVERY = 4  # then every this many switchings try without
STALE_SEC = 3 * 3600  # an indoor sensor silent for this long is not trusted
# With a switch there is no second thermometer to fall back to, and a coarse
# sensor may really show the same value for hours.
STALE_SWITCH_SEC = 12 * 3600
BLIND_SEC = 15 * 60  # time without any temperature before the switch goes on
REPORTED_ACTIONS = {HVACAction.HEATING.value, HVACAction.IDLE.value}
OFFSET_K = SLOT_MIN / (24 * 60)  # sensor offset follows over about a day
OFFSET_MISS = 0.5  # °C of difference that counts at most
TURN_HOURS = 3  # time around a target change in which the room is on its way

type BoilerConfigEntry = ConfigEntry[BoilerCoordinator]


def _number(value: Any) -> float | None:
    """Return a finite number or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if -100 < number < 200 else None


def _shift() -> int:
    """Return the number of slots the local clock is ahead of UTC."""
    offset = dt_util.as_local(dt_util.utcnow()).utcoffset()
    return int(offset.total_seconds()) // SLOT_SEC if offset else 0


def _night(options: Mapping[str, Any]) -> Night | None:
    """Return the night set in the options, if any."""
    start = dt_util.parse_time(options.get(CONF_NIGHT_START) or "")
    end = dt_util.parse_time(options.get(CONF_NIGHT_END) or "")
    if start is None or end is None:
        return None
    return Night(start, end, float(options.get(CONF_NIGHT_DROP, DEFAULT_NIGHT_DROP)))


class BoilerCoordinator:
    """Reads the sensors, runs the engine and operates the boiler.

    The boiler is either a thermostat, whose setpoint is moved to open and
    close the valve, or a switch, which is turned on and off.
    """

    def __init__(self, hass: HomeAssistant, entry: BoilerConfigEntry) -> None:
        """Set up from the config entry."""
        options = entry.options
        self.hass = hass
        self.entry = entry
        self.boiler: str = options[CONF_BOILER]
        self.is_switch = self.boiler.split(".")[0] in SWITCH_DOMAINS
        self.outdoor: str = options[CONF_OUTDOOR]
        self.indoor: str | None = options.get(CONF_INDOOR)
        self.valve_sensor: str | None = options.get(CONF_VALVE)
        self.hysteresis = float(options.get(CONF_HYSTERESIS, DEFAULT_HYSTERESIS))
        self.forced_step = _number(options.get(CONF_STEP))
        min_run = float(options.get(CONF_MIN_RUN, DEFAULT_MIN_RUN))
        self.engine = Engine(min_run=max(1, round(min_run / SLOT_MIN)), shift=_shift())

        self.target: float | None = None  # the usual one, outside the night
        self.night = _night(options)
        # Set by hand during a night: target, time until which it counts.
        self._tonight: tuple[float, float] | None = None
        self.preset = PRESET_SMART
        # Only for switches and for thermostats without an "off" mode.
        self.switched_off = False
        self.offset = 0.0  # boiler thermostat minus indoor sensor
        self.offset_known = False
        self.t_out: float | None = None
        self.valve = False  # actual state, reported or derived
        self.valve_source = "calculated"
        # Some thermostats report "heating" whenever they are on. Only one
        # that has also reported "idle" says something about the valve.
        self._actions: set[str] = set()
        self.last_learned: datetime | None = None
        # None while the room is on its way between day and night target.
        self.deviations: deque[float | None] = deque(maxlen=SLOTS_PER_DAY)

        self._open_sec = 0.0
        self._since: float | None = None  # last time the valve was accounted for
        self._slot_start: float | None = None
        self._sent: tuple[float, float] | None = None  # setpoint, time
        self._room_seen = dt_util.utcnow().timestamp()
        # While the reported valve is not as planned: plan, since, pushed at once
        self._behind: tuple[bool, float, bool] | None = None
        self._hard = {True: 0, False: 0}  # per direction, see HARD_AFTER
        self._tries = {True: 0, False: 0}
        self._cancel_recheck: Callable[[], None] | None = None
        self._learning = False
        self._resets = 0
        self._stopped = False
        self._listeners: set[Callable[[], None]] = set()
        key = f"{DOMAIN}.{entry.entry_id}"
        self._store: Store[dict[str, Any]] = Store(hass, 1, key)
        # Years of data, written once a day and apart from the hourly file.
        self._archive_store: Store[dict[str, Any]] = Store(
            hass, 1, f"{key}.archive", serialize_in_event_loop=False
        )

    # -- lifecycle ---------------------------------------------------------

    async def async_start(self) -> None:
        """Restore the learned state and start listening."""
        if data := await self._store.async_load():
            self._restore(data)
        if stored := await self._archive_store.async_load():
            self.engine.archive = await self.hass.async_add_executor_job(
                lambda: [Day.from_list(day) for day in stored["days"]]
            )
        await self._async_archive_days()
        sources = [self.boiler, self.outdoor, self.indoor, self.valve_sensor]
        entry = self.entry
        entry.async_on_unload(
            async_track_state_change_event(
                self.hass, [s for s in sources if s], self._async_source_changed
            )
        )
        entry.async_on_unload(
            async_track_utc_time_change(
                self.hass, self._async_slot, minute=f"/{SLOT_MIN}", second=0
            )
        )
        entry.async_on_unload(
            self.hass.async_add_shutdown_job(HassJob(self.async_stop))
        )
        self._account_valve()
        await self._async_write_setpoint()

    async def async_stop(self) -> None:
        """Hand control back to the boiler thermostat and save."""
        if self._stopped:
            return
        self._stopped = True
        if self._cancel_recheck:
            self._cancel_recheck()
        await self._async_write_setpoint()
        await self._store.async_save(self._as_dict())

    async def async_forget(self) -> None:
        """Delete the stored data, when the entry is removed."""
        await self._store.async_remove()
        await self._archive_store.async_remove()

    async def _async_archive_days(self) -> None:
        """Move finished days to the archive and save it.

        Saved right away: a delayed save could still run after a reload or a
        reset and bring old data back.
        """
        if not self.engine.archive_days():
            return
        resets, days = self._resets, list(self.engine.archive)
        data = await self.hass.async_add_executor_job(
            lambda: {"days": [day.as_list() for day in days]}
        )
        if resets == self._resets:
            await self._archive_store.async_save(data)

    async def async_reset_learning(self) -> None:
        """Start learning from scratch; settings stay as they are."""
        _LOGGER.info("Learned data of %s reset", self.entry.title)
        self._resets += 1  # a fit that is still running must not come back
        self.engine.forget()
        self.deviations.clear()
        self.offset, self.offset_known = 0.0, False
        self.last_learned = None
        self._hard = {True: 0, False: 0}
        self._tries = {True: 0, False: 0}
        self._behind = None
        await self._archive_store.async_remove()
        await self._store.async_save(self._as_dict())
        self._notify()

    def _as_dict(self) -> dict[str, Any]:
        engine = self.engine
        history = engine.history
        return {
            "target": self.target,
            "night": repr(self.night),
            "tonight": self._tonight,
            "preset": self.preset,
            "switched_off": self.switched_off,
            "offset": round(self.offset, 3) if self.offset_known else None,
            "indoor": self.indoor,
            "boiler": self.boiler,
            "actions": sorted(self._actions),
            "valve": engine.valve,
            "model": engine.model.as_dict(),
            "fits": engine.fits,
            "archived": engine.archived,
            "profile": list(engine.profile),
            "error": engine.error,
            "last_learned": self.last_learned and self.last_learned.isoformat(),
            "deviations": list(self.deviations),
            "slot": [s.slot for s in history],
            "t_in": [s.t_in for s in history],
            "t_out": [s.t_out for s in history],
            "open": [s.valve for s in history],
        }

    def _restore(self, data: dict[str, Any]) -> None:
        engine = self.engine
        self.target = data["target"]
        if data.get("tonight") and data["night"] == repr(self.night):  # 1.5.0
            self._tonight = tuple(data["tonight"])
        self.preset = data["preset"]
        self.switched_off = data["switched_off"]
        if data["offset"] is not None and data["indoor"] == self.indoor:
            self.offset, self.offset_known = data["offset"], True
        if data.get("boiler") == self.boiler:  # both added in 1.2.0
            self._actions.update(data["actions"])
        if data["last_learned"]:
            self.last_learned = dt_util.parse_datetime(data["last_learned"])
        self.deviations.extend(data["deviations"])
        engine.valve = self.valve = data["valve"]
        engine.model = ThermalModel(**data["model"])
        engine.fits, engine.error = data["fits"], data["error"]
        engine.archived = data.get("archived", 0)  # both added in 1.4.0
        engine.profile = as_week(data.get("profile", ()), engine.shift)  # a week: 1.6.0
        columns = (data["slot"], data["t_in"], data["t_out"], data["open"])
        engine.history = [Sample(*row) for row in zip(*columns, strict=True)]
        engine.replay()
        if engine.history:
            self.t_out = engine.history[-1].t_out

    # -- what the entities use ---------------------------------------------

    @callback
    def async_add_listener(self, update: Callable[[], None]) -> Callable[[], None]:
        """Call `update` whenever something changed."""
        self._listeners.add(update)
        return lambda: self._listeners.discard(update)

    @callback
    def _notify(self) -> None:
        for update in list(self._listeners):
            update()

    @property
    def available(self) -> bool:
        """Return whether the boiler can be read."""
        return self._state(self.boiler) is not None

    @property
    def is_on(self) -> bool:
        """Return whether heating is switched on."""
        if self.is_switch:
            return not self.switched_off
        boiler = self._state(self.boiler)
        return not self.switched_off and not (boiler and boiler.state == STATE_OFF)

    @property
    def is_night(self) -> bool:
        """Return whether the lower night target counts now."""
        now = dt_util.as_local(dt_util.utcnow())
        return self.night is not None and self.night.covers(now)

    def _target_at(self, moment: datetime) -> float:
        if self.night is None:
            return self.target
        if self._tonight and moment.timestamp() < self._tonight[1]:
            return self._tonight[0]
        if self.night.covers(dt_util.as_local(moment)):
            return self.target - self.night.drop
        return self.target

    @property
    def target_now(self) -> float | None:
        """Return the temperature to hold at this time of the day."""
        return None if self.target is None else self._target_at(dt_util.utcnow())

    @property
    def targets(self) -> float | np.ndarray:
        """Return what the planner aims at: one value or one for every slot.

        It knows a rise ahead, to warm up in time, but not a drop: nobody
        wants the room to cool down before the night begins.
        """
        if self.night is None:
            return self.target
        now = dt_util.utcnow()
        slots = [timedelta(minutes=SLOT_MIN * (i + 0.5)) for i in range(LONG_HORIZON)]
        ahead = np.array([self._target_at(now + slot) for slot in slots])
        return np.maximum(ahead, self._target_at(now))

    def _on_the_way(self, room: float) -> bool:
        """Return whether the room is moving between day and night target."""
        now, target = dt_util.utcnow(), self.target_now
        around = [target]
        for hours in range(1, TURN_HOURS + 1):
            gap = timedelta(hours=hours)
            around.append(self._target_at(now - gap))
            around.append(max(target, self._target_at(now + gap)))
        return min(around) < max(around) and min(around) <= room <= max(around)

    async def async_set_target(self, target: float) -> None:
        """Change the temperature to hold; at night only for this night."""
        if self.is_night and self.target is not None:
            end = self.night.ends_after(dt_util.as_local(dt_util.utcnow()))
            self._tonight = (target, end.timestamp())
        else:
            self.target = target
        if self._smart and self.engine.t_est is not None and self.t_out is not None:
            self.engine.plan(self.targets, self.t_out)
        await self._async_settings_changed()

    async def async_set_preset(self, preset: str) -> None:
        """Choose between learned control and the plain thermostat."""
        self.preset = preset
        await self._async_settings_changed()

    async def async_set_on(self, on: bool) -> None:
        """Switch heating on or off."""
        if self.is_switch:
            self.switched_off = not on
            await self._async_settings_changed()
            return
        boiler = self._state(self.boiler)
        modes = boiler.attributes.get(ATTR_HVAC_MODES, []) if boiler else []
        self.switched_off = not on and HVACMode.OFF not in modes
        if on and boiler and boiler.state == STATE_OFF:
            choices = [m for m in (HVACMode.HEAT, HVACMode.AUTO) if m in modes]
            choices += [m for m in modes if m != HVACMode.OFF]
            if choices:
                await self._async_call(SERVICE_SET_HVAC_MODE, ATTR_HVAC_MODE, choices[0])
        elif not on and not self.switched_off:
            await self._async_call(SERVICE_SET_HVAC_MODE, ATTR_HVAC_MODE, HVACMode.OFF)
        await self._async_settings_changed()

    async def _async_settings_changed(self) -> None:
        self._store.async_delay_save(self._as_dict, 10)
        await self._async_write_setpoint()
        self._notify()

    # -- readings ----------------------------------------------------------

    def _state(self, entity_id: str | None) -> State | None:
        state = self.hass.states.get(entity_id) if entity_id else None
        if state is None or state.state == STATE_UNAVAILABLE:
            return None
        # Some thermostats report no mode but still have temperatures.
        if state.state == STATE_UNKNOWN and entity_id != self.boiler:
            return None
        return state

    @property
    def boiler_temperature(self) -> float | None:
        """Return the temperature the boiler thermostat acts on."""
        if self.is_switch:
            return None
        state = self._state(self.boiler)
        return _number(state.attributes.get(ATTR_CURRENT_TEMPERATURE)) if state else None

    @property
    def room_temperature(self) -> float | None:
        """Return the temperature to hold constant."""
        boiler = self.boiler_temperature
        if (reading := self._indoor_reading()) is not None:
            return reading
        return None if boiler is None else boiler - self.offset

    def _indoor_reading(self) -> float | None:
        state = self._state(self.indoor)
        if state is None:
            return None
        age = dt_util.utcnow().timestamp() - state.last_reported.timestamp()
        limit = STALE_SWITCH_SEC if self.is_switch else STALE_SEC
        return _number(state.state) if age < limit else None

    def _read_outdoor(self) -> None:
        """Update the outdoor temperature; keep the last one if it is gone."""
        if (state := self._state(self.outdoor)) is None:
            return
        raw = (
            state.attributes.get(ATTR_TEMPERATURE)
            if state.domain == "weather"
            else state.state
        )
        if (value := _number(raw)) is not None:
            self.t_out = value

    def _account_valve(self) -> None:
        """Add up the open time and update the valve state."""
        now = dt_util.utcnow().timestamp()
        if self._since is not None and self.valve:
            self._open_sec += now - self._since
        self._since = now
        if self._slot_start is None:
            self._slot_start = now

        if (sensor := self._state(self.valve_sensor)) is not None:
            self.valve = sensor.state in (STATE_ON, STATE_OPEN)
            self.valve_source = "sensor"
            return
        if (boiler := self._state(self.boiler)) is None:
            return
        if self.is_switch:
            self.valve = boiler.state == STATE_ON
            self.valve_source = "switch"
            return
        action = boiler.attributes.get(ATTR_HVAC_ACTION)
        if boiler.state != STATE_OFF and action in REPORTED_ACTIONS:
            self._actions.add(str(action))
            if self._actions == REPORTED_ACTIONS:
                self.valve = action == HVACAction.HEATING
                self.valve_source = "hvac_action"
                return
        self.valve_source = "calculated"
        setpoint = _number(boiler.attributes.get(ATTR_TEMPERATURE))
        measured = self.boiler_temperature
        if boiler.state == STATE_OFF:
            self.valve = False
        elif setpoint is not None and measured is not None:
            self.valve = thermostat_valve(
                measured, setpoint, self.hysteresis, self.valve
            )

    # -- control -----------------------------------------------------------

    @property
    def _smart(self) -> bool:
        return self.preset == PRESET_SMART and self.is_on

    async def _async_source_changed(self, _event: Event) -> None:
        """React to a new reading."""
        self._read_outdoor()
        self._account_valve()
        await self._async_write_setpoint()
        self._notify()

    async def _async_slot(self, now: datetime) -> None:
        """Finish a five-minute slot: record, plan, act and maybe learn."""
        if self._stopped:
            return
        self._read_outdoor()
        self._account_valve()
        start, self._slot_start = self._slot_start, self._since
        opened, self._open_sec = self._open_sec, 0.0
        room, boiler = self.room_temperature, self.boiler_temperature
        if room is None or self.t_out is None or self.target is None:
            await self._async_write_setpoint()
            return

        reading = self._indoor_reading()
        if reading is not None and boiler is not None:
            gap = boiler - reading - self.offset
            if self.offset_known:  # a frozen sensor must not pull it away
                gap = OFFSET_K * max(-OFFSET_MISS, min(OFFSET_MISS, gap))
            self.offset += gap
            self.offset_known = True

        share = min(1.0, opened / max(1.0, self._since - start))
        engine = self.engine
        engine.shift = _shift()  # daylight saving time moves it
        engine.step(
            now.timestamp(), room, self.t_out, share, self.targets if self._smart else None
        )
        if self.is_on:
            miss = round(abs(room - self.target_now), 2)
            self.deviations.append(None if self._on_the_way(room) else miss)
        await self._async_write_setpoint()

        slot = int(now.timestamp() // SLOT_SEC)
        if slot % SAVE_EVERY == 0:
            await self._async_archive_days()
            await self._store.async_save(self._as_dict())
        self._notify()
        if slot % LEARN_EVERY == 0 or engine.fits == 0 and slot % SAVE_EVERY == 0:
            await self._async_learn()

    async def _async_learn(self) -> None:
        if self._learning:
            return
        self._learning = True
        engine, resets = self.engine, self._resets
        try:
            result = await self.hass.async_add_executor_job(
                fit, list(engine.history), engine.model, list(engine.archive), engine.shift
            )
        finally:
            self._learning = False
        if resets != self._resets:
            return
        engine.apply_fit(result)
        if result.accepted:
            self.last_learned = dt_util.utcnow()
            _LOGGER.debug("Learned %s from %s windows", result.model, result.windows)
            self._notify()

    def _wanted_setpoint(self, boiler: State) -> float | None:
        """Return the setpoint the boiler thermostat should have now."""
        attributes = boiler.attributes
        current = _number(attributes.get(ATTR_TEMPERATURE))
        if self.target is None:
            self.target = DEFAULT_TARGET if current is None else current
        step = (
            self.forced_step
            or _number(attributes.get(ATTR_TARGET_TEMP_STEP))
            or DEFAULT_STEP
        )
        low = _number(attributes.get(ATTR_MIN_TEMP)) or 5.0
        high = _number(attributes.get(ATTR_MAX_TEMP)) or 35.0
        if self.switched_off:
            return low
        # Nobody would end the night for a thermostat left on its own.
        goal = self.target if self._stopped else self.target_now
        goal += self.offset  # as the boiler thermostat sees it
        measured = self.boiler_temperature
        ready = self.engine.t_est is not None and measured is not None
        if not self._smart or self._stopped or not ready:
            return round(min(high, max(low, round(goal / step) * step)), 2)
        valve = self._planned_valve(measured - self.offset)
        return wanted_setpoint(
            valve,
            measured,
            goal,
            current,
            hysteresis=self.hysteresis,
            step=step,
            low=low,
            high=high,
            push=self._push(valve),
        )

    def _planned_valve(self, room: float) -> bool:
        """Return the valve state to have now.

        Far from the target the plan does not count. That catches a frozen
        indoor sensor or a badly wrong model.
        """
        if room > np.max(self.targets) + SAFETY_BAND:
            return False
        if room < self.target_now - SAFETY_BAND:
            return True
        return self.engine.valve

    def _push(self, valve: bool) -> int:
        """Return 1 when the setpoint must go one step further.

        A thermostat that reports 0.5 °C steps may decide on 0.1 °C. Then a
        setpoint 0.5 °C from the reported temperature does not always switch
        it, and one more step does. That step is added when the reported
        valve has not followed for ESCALATE_SEC, or at once when this was
        needed for the last switchings in the same direction.
        """
        reported = self.valve_source in ("hvac_action", "sensor")
        now = dt_util.utcnow().timestamp()
        if self._behind is not None:
            plan, since, at_once = self._behind
            if not reported or plan != valve:
                self._behind = None
            elif self.valve == valve:
                if not at_once:  # only these tell whether a push was needed
                    pushed = now - since >= ESCALATE_SEC
                    self._hard[valve] = self._hard[valve] + 1 if pushed else 0
                self._behind = None
        if not reported or self.valve == valve:
            return 0
        if self._behind is None:
            at_once = False
            if self._hard[valve] >= HARD_AFTER:
                self._tries[valve] += 1
                at_once = self._tries[valve] % RETRY_EVERY != 0
            self._behind = (valve, now, at_once)
            if self._cancel_recheck:
                self._cancel_recheck()
            self._cancel_recheck = async_call_later(
                self.hass, ESCALATE_SEC + 1, self._async_recheck
            )
        _plan, since, at_once = self._behind
        return int(at_once or now - since >= ESCALATE_SEC)

    async def _async_recheck(self, _now: datetime) -> None:
        self._cancel_recheck = None
        await self._async_write_setpoint()

    async def _async_write_setpoint(self) -> None:
        """Send the setpoint if the boiler does not have it yet."""
        boiler = self._state(self.boiler)
        if self.is_switch:
            await self._async_write_switch(boiler)
            return
        if boiler is None or boiler.state == STATE_OFF:
            return
        if (value := self._wanted_setpoint(boiler)) is None:
            return
        current = _number(boiler.attributes.get(ATTR_TEMPERATURE))
        if current is not None and abs(current - value) < 0.01:
            return
        now = dt_util.utcnow().timestamp()
        if self._sent and self._sent[0] == value and now - self._sent[1] < RESEND_SEC:
            return
        self._sent = (value, now)
        await self._async_call(SERVICE_SET_TEMPERATURE, ATTR_TEMPERATURE, value)

    def _wanted_switch(self, is_on: bool) -> bool:
        """Return the state the boiler switch should have now."""
        if self.target is None:
            self.target = DEFAULT_TARGET
        now = dt_util.utcnow().timestamp()
        room = self.room_temperature
        if room is not None:
            self._room_seen = now
        if self.switched_off:
            return False
        if self._stopped:
            return True  # the boiler's own thermostat takes over
        if room is None:
            # Better warm up to the boiler's own limit than freeze.
            return is_on or now - self._room_seen >= BLIND_SEC
        if not self._smart or self.engine.t_est is None:
            return thermostat_valve(room, self.target_now, self.hysteresis, is_on)
        return self._planned_valve(room)

    async def _async_write_switch(self, boiler: State | None) -> None:
        """Turn the boiler switch on or off if it is not yet."""
        if boiler is None:
            return
        is_on = boiler.state == STATE_ON
        if (wanted := self._wanted_switch(is_on)) == is_on:
            return
        now = dt_util.utcnow().timestamp()
        if self._sent and self._sent[0] == wanted and now - self._sent[1] < RESEND_SEC:
            return
        self._sent = (wanted, now)
        await self._async_call(SERVICE_TURN_ON if wanted else SERVICE_TURN_OFF)

    async def _async_call(
        self, service: str, key: str | None = None, value: Any = None
    ) -> None:
        try:
            await self.hass.services.async_call(
                self.boiler.split(".")[0],
                service,
                {ATTR_ENTITY_ID: self.boiler, **({key: value} if key else {})},
                blocking=True,
            )
        except HomeAssistantError as err:
            _LOGGER.warning("%s for %s failed: %s", service, self.boiler, err)
