"""Shared entity code."""

from __future__ import annotations

from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity import Entity

from .const import DOMAIN
from .coordinator import BoilerCoordinator


class BoilerEntity(Entity):
    """An entity fed by the coordinator."""

    _attr_has_entity_name = True
    _attr_should_poll = False

    def __init__(self, coordinator: BoilerCoordinator, key: str) -> None:
        """Attach to the coordinator."""
        entry = coordinator.entry
        self.coordinator = coordinator
        self._attr_translation_key = key
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            entry_type=DeviceEntryType.SERVICE,
        )

    async def async_added_to_hass(self) -> None:
        """Start following the coordinator."""
        self.async_on_remove(self.coordinator.async_add_listener(self._refresh))
        self._load()

    def _refresh(self) -> None:
        self._load()
        self.async_write_ha_state()

    def _load(self) -> None:
        """Copy the coordinator's values to the entity."""
        raise NotImplementedError
