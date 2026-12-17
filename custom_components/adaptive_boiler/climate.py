"""The thermostat the user operates."""

from __future__ import annotations

from typing import Any

from homeassistant.components.climate import (
    ATTR_HVAC_MODE,
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.const import ATTR_TEMPERATURE, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import PRESET_BASIC, PRESET_SMART
from .coordinator import BoilerConfigEntry, BoilerCoordinator
from .entity import BoilerEntity

# Home Assistant 2026.11 renamed the temperature properties of climate
# entities. Older versions only know the old names, newer ones warn about them.
_NATIVE = "native_" if hasattr(ClimateEntity, "native_target_temperature") else ""
_ATTR_UNIT = f"_attr_{_NATIVE}temperature_unit"
_ATTR_CURRENT = f"_attr_{_NATIVE}current_temperature"
_ATTR_TARGET = f"_attr_{_NATIVE}target_temperature"


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BoilerConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Create the thermostat."""
    async_add_entities([AdaptiveThermostat(entry.runtime_data)])


class AdaptiveThermostat(BoilerEntity, ClimateEntity):
    """Thermostat that holds the target by steering the boiler's setpoint."""

    _attr_name = None
    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.OFF]
    _attr_preset_modes = [PRESET_SMART, PRESET_BASIC]
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.PRESET_MODE
        | ClimateEntityFeature.TURN_ON
        | ClimateEntityFeature.TURN_OFF
    )
    _attr_min_temp = 10
    _attr_max_temp = 30
    _attr_target_temperature_step = 0.5

    def __init__(self, coordinator: BoilerCoordinator) -> None:
        """Initialize."""
        super().__init__(coordinator, "boiler")
        setattr(self, _ATTR_UNIT, UnitOfTemperature.CELSIUS)

    def _load(self) -> None:
        data = self.coordinator
        self._attr_available = data.available
        setattr(self, _ATTR_CURRENT, data.room_temperature)
        setattr(self, _ATTR_TARGET, data.target_now)
        self._attr_preset_mode = data.preset
        self._attr_hvac_mode = HVACMode.HEAT if data.is_on else HVACMode.OFF
        self._attr_extra_state_attributes = {"valve_source": data.valve_source}
        if data.night:
            self._attr_extra_state_attributes |= {
                "night": data.is_night,
                "day_target": data.target,
            }
        if not data.is_on:
            self._attr_hvac_action = HVACAction.OFF
        else:
            self._attr_hvac_action = (
                HVACAction.HEATING if data.valve else HVACAction.IDLE
            )

    async def async_set_temperature(self, **kwargs: Any) -> None:
        """Change the temperature to hold."""
        if (mode := kwargs.get(ATTR_HVAC_MODE)) is not None:
            await self.async_set_hvac_mode(mode)
        if (target := kwargs.get(ATTR_TEMPERATURE)) is not None:
            await self.coordinator.async_set_target(target)

    async def async_set_preset_mode(self, preset_mode: str) -> None:
        """Switch learned control on or off."""
        await self.coordinator.async_set_preset(preset_mode)

    async def async_set_hvac_mode(self, hvac_mode: HVACMode) -> None:
        """Switch heating on or off."""
        await self.coordinator.async_set_on(hvac_mode != HVACMode.OFF)

    async def async_turn_on(self) -> None:
        """Switch heating on."""
        await self.coordinator.async_set_on(True)

    async def async_turn_off(self) -> None:
        """Switch heating off."""
        await self.coordinator.async_set_on(False)
