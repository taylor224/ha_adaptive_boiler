"""Keeps a room at a constant temperature with a ±hysteresis boiler thermostat."""

from __future__ import annotations

from homeassistant.const import Platform
from homeassistant.core import HomeAssistant

from .coordinator import BoilerConfigEntry, BoilerCoordinator

PLATFORMS = [Platform.BUTTON, Platform.CLIMATE, Platform.SENSOR]


async def async_setup_entry(hass: HomeAssistant, entry: BoilerConfigEntry) -> bool:
    """Set up one boiler zone."""
    coordinator = BoilerCoordinator(hass, entry)
    await coordinator.async_start()
    entry.runtime_data = coordinator
    entry.async_on_unload(entry.add_update_listener(_async_reload))
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def _async_reload(hass: HomeAssistant, entry: BoilerConfigEntry) -> None:
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: BoilerConfigEntry) -> bool:
    """Stop controlling the boiler."""
    if unloaded := await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        await entry.runtime_data.async_stop()
    return unloaded


async def async_remove_entry(hass: HomeAssistant, entry: BoilerConfigEntry) -> None:
    """Delete the learned data."""
    await BoilerCoordinator(hass, entry).async_forget()
