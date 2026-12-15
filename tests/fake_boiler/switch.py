"""A boiler that only offers an on/off switch."""

from __future__ import annotations

from homeassistant.components.switch import SwitchEntity


async def async_setup_platform(hass, config, async_add_entities, discovery_info=None):
    entity = FakeSwitch(hass.data["fake_house"])
    hass.data["fake_boiler"] = entity
    async_add_entities([entity])


class FakeSwitch(SwitchEntity):
    _attr_name = "Boiler"
    _attr_unique_id = "fake_switch"
    _attr_should_poll = False

    def __init__(self, house) -> None:
        self.house = house
        self.calls = []

    @property
    def is_on(self) -> bool:
        return self.house.power

    def publish(self) -> None:
        self.async_write_ha_state()

    async def async_turn_on(self, **kwargs) -> None:
        self.calls.append(True)
        self.house.power = True
        self.publish()

    async def async_turn_off(self, **kwargs) -> None:
        self.calls.append(False)
        self.house.power = False
        self.publish()
