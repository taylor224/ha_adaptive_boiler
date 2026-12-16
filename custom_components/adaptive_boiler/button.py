"""Button that starts learning from scratch."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .coordinator import BoilerConfigEntry, BoilerCoordinator
from .entity import BoilerEntity


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BoilerConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Create the button."""
    async_add_entities([ResetLearningButton(entry.runtime_data)])


class ResetLearningButton(BoilerEntity, ButtonEntity):
    """Deletes the learned model, the recorded history and the statistics."""

    _attr_entity_category = EntityCategory.CONFIG

    def __init__(self, coordinator: BoilerCoordinator) -> None:
        """Initialize."""
        super().__init__(coordinator, "reset_learning")

    def _load(self) -> None:
        """Nothing to show."""

    async def async_press(self) -> None:
        """Reset the learned data."""
        await self.coordinator.async_reset_learning()
