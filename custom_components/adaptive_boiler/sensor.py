"""Sensors that show what was learned and how well it works."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import (
    PERCENTAGE,
    EntityCategory,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .coordinator import BoilerConfigEntry, BoilerCoordinator
from .entity import BoilerEntity
from .model import DT, SLOTS_PER_DAY


def _forecast(data: BoilerCoordinator) -> float | None:
    if data.t_out is None or data.target is None or not data.is_on:
        return None
    return data.engine.forecast(data.t_out, data.targets)


def _deviation(data: BoilerCoordinator) -> float | None:
    values = [v for v in data.deviations if v is not None]
    return sum(values) / len(values) if values else None


def _open_share(data: BoilerCoordinator) -> float | None:
    recent = data.engine.history[-SLOTS_PER_DAY:]
    return 100 * sum(s.valve for s in recent) / len(recent) if recent else None


def _needed_share(data: BoilerCoordinator) -> float | None:
    if data.t_out is None or data.target is None:
        return None
    return 100 * float(data.engine.needed_duty(data.target_now, data.t_out))


def _floor_lag(data: BoilerCoordinator) -> float:
    model = data.engine.model
    return 60 * (model.delay * DT + model.lag)


@dataclass(frozen=True, kw_only=True)
class BoilerSensorDescription(SensorEntityDescription):
    """A sensor and where its value comes from."""

    value: Callable[[BoilerCoordinator], float | datetime | None]
    attributes: Callable[[BoilerCoordinator], dict[str, Any]] | None = None


SENSORS = (
    BoilerSensorDescription(
        key="forecast",
        device_class=SensorDeviceClass.TEMPERATURE,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=1,
        value=_forecast,
    ),
    BoilerSensorDescription(
        key="deviation",
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=2,
        value=_deviation,
    ),
    BoilerSensorDescription(
        key="open_share",
        native_unit_of_measurement=PERCENTAGE,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        value=_open_share,
    ),
    BoilerSensorDescription(
        key="needed_share",
        native_unit_of_measurement=PERCENTAGE,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        value=_needed_share,
    ),
    BoilerSensorDescription(
        key="prediction_error",
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=2,
        entity_category=EntityCategory.DIAGNOSTIC,
        value=lambda data: data.engine.error,
    ),
    BoilerSensorDescription(
        key="floor_lag",
        native_unit_of_measurement=UnitOfTime.MINUTES,
        state_class=SensorStateClass.MEASUREMENT,
        suggested_display_precision=0,
        entity_category=EntityCategory.DIAGNOSTIC,
        value=_floor_lag,
    ),
    BoilerSensorDescription(
        key="last_learned",
        device_class=SensorDeviceClass.TIMESTAMP,
        entity_category=EntityCategory.DIAGNOSTIC,
        value=lambda data: data.last_learned,
        attributes=lambda data: {
            "runs": data.engine.fits,
            "recorded_hours": round(len(data.engine.history) * DT),
            "archived_days": len(data.engine.archive),
            "similar_days_used": data.engine.archived,
            "drift": round(data.engine.drift, 2),
            "pattern_today": data.engine.pattern(),
            **{k: round(v, 3) for k, v in data.engine.model.as_dict().items()},
        },
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: BoilerConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Create the sensors."""
    async_add_entities(BoilerSensor(entry.runtime_data, d) for d in SENSORS)


class BoilerSensor(BoilerEntity, SensorEntity):
    """One value of the coordinator."""

    entity_description: BoilerSensorDescription
    _unrecorded_attributes = frozenset({"pattern_today"})

    def __init__(
        self, coordinator: BoilerCoordinator, description: BoilerSensorDescription
    ) -> None:
        """Initialize."""
        super().__init__(coordinator, description.key)
        self.entity_description = description

    def _load(self) -> None:
        description = self.entity_description
        self._attr_native_value = description.value(self.coordinator)
        if description.attributes:
            self._attr_extra_state_attributes = description.attributes(self.coordinator)
