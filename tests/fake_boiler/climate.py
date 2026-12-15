"""Climate platform around tests/house.py."""

from __future__ import annotations

from homeassistant.components.climate import (
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.const import UnitOfTemperature

NATIVE = "native_" if hasattr(ClimateEntity, "native_target_temperature") else ""


async def async_setup_platform(hass, config, async_add_entities, discovery_info=None):
    entity = FakeBoiler(hass.data["fake_house"])
    hass.data["fake_boiler"] = entity
    async_add_entities([entity])


class FakeBoiler(ClimateEntity):
    _attr_name = "Wall thermostat"
    _attr_unique_id = "fake"
    _attr_should_poll = False
    _attr_hvac_modes = [HVACMode.HEAT, HVACMode.OFF]
    _attr_hvac_mode = HVACMode.HEAT
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.TURN_ON
        | ClimateEntityFeature.TURN_OFF
    )
    _attr_min_temp = 5
    _attr_max_temp = 40
    _attr_target_temperature_step = 0.5

    def __init__(self, house) -> None:
        self.house = house
        self.calls = []
        self.reports = None  # None, "always" heating, or the "real" valve
        setattr(self, f"_attr_{NATIVE}temperature_unit", UnitOfTemperature.CELSIUS)
        self.load()

    def load(self) -> None:
        setattr(self, f"_attr_{NATIVE}current_temperature", self.house.reported)
        setattr(self, f"_attr_{NATIVE}target_temperature", self.house.setpoint)

    @property
    def hvac_action(self):
        if self.reports is None:
            return None
        if self.reports == "always" or self.house.valve:
            return HVACAction.HEATING
        return HVACAction.IDLE

    def publish(self) -> None:
        self.load()
        self.async_write_ha_state()

    async def async_set_temperature(self, **kwargs) -> None:
        self.calls.append(kwargs["temperature"])
        self.house.write(kwargs["temperature"])
        self.publish()

    async def async_set_hvac_mode(self, hvac_mode) -> None:
        self._attr_hvac_mode = hvac_mode
        self.publish()
