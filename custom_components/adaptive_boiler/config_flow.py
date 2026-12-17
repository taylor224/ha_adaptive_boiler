"""Setup dialog."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import voluptuous as vol

from homeassistant.const import CONF_NAME, UnitOfTemperature
from homeassistant.helpers import entity_registry as er, selector
from homeassistant.helpers.schema_config_entry_flow import (
    SchemaCommonFlowHandler,
    SchemaConfigFlowHandler,
    SchemaFlowError,
    SchemaFlowFormStep,
    SchemaOptionsFlowHandler,
)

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
    DOMAIN,
    SWITCH_DOMAINS,
)


def _number(low: float, high: float, step: float, unit: str) -> selector.NumberSelector:
    return selector.NumberSelector(
        selector.NumberSelectorConfig(
            min=low,
            max=high,
            step=step,
            unit_of_measurement=unit,
            mode=selector.NumberSelectorMode.BOX,
        )
    )


TEMPERATURE = {"domain": "sensor", "device_class": "temperature"}

OPTIONS = vol.Schema(
    {
        vol.Required(CONF_BOILER): selector.EntitySelector(
            selector.EntitySelectorConfig(
                filter=[{"domain": ["climate", *SWITCH_DOMAINS]}]
            )
        ),
        vol.Required(CONF_OUTDOOR): selector.EntitySelector(
            selector.EntitySelectorConfig(filter=[TEMPERATURE, {"domain": "weather"}])
        ),
        vol.Optional(CONF_INDOOR): selector.EntitySelector(
            selector.EntitySelectorConfig(filter=[TEMPERATURE])
        ),
        vol.Optional(CONF_VALVE): selector.EntitySelector(
            selector.EntitySelectorConfig(
                filter=[{"domain": ["binary_sensor", "switch", "valve"]}]
            )
        ),
        vol.Required(CONF_HYSTERESIS, default=DEFAULT_HYSTERESIS): _number(
            0.1, 3, 0.1, "°C"
        ),
        vol.Optional(CONF_STEP): selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=["0.1", "0.5", "1"],
                mode=selector.SelectSelectorMode.DROPDOWN,
            )
        ),
        vol.Required(CONF_MIN_RUN, default=DEFAULT_MIN_RUN): _number(5, 60, 5, "min"),
        vol.Optional(CONF_NIGHT_START): selector.TimeSelector(),
        vol.Optional(CONF_NIGHT_END): selector.TimeSelector(),
        vol.Required(CONF_NIGHT_DROP, default=DEFAULT_NIGHT_DROP): _number(
            0.5, 5, 0.5, "°C"
        ),
    }
)
SETUP = vol.Schema({vol.Required(CONF_NAME): selector.TextSelector()}).extend(
    OPTIONS.schema
)


async def _validate(
    handler: SchemaCommonFlowHandler, user_input: dict[str, Any]
) -> dict[str, Any]:
    """Refuse setups that cannot work."""
    flow = handler.parent_handler
    hass = flow.hass
    if hass.config.units.temperature_unit != UnitOfTemperature.CELSIUS:
        raise SchemaFlowError("celsius_only")
    boiler = user_input[CONF_BOILER]
    registered = er.async_get(hass).async_get(boiler)
    if registered and registered.platform == DOMAIN:
        raise SchemaFlowError("own_entity")
    if boiler.split(".")[0] in SWITCH_DOMAINS and not user_input.get(CONF_INDOOR):
        raise SchemaFlowError("indoor_required")
    start, end = user_input.get(CONF_NIGHT_START), user_input.get(CONF_NIGHT_END)
    if bool(start) != bool(end):
        raise SchemaFlowError("night_incomplete")
    if start and start == end:
        raise SchemaFlowError("night_empty")
    editing = flow.config_entry if isinstance(flow, SchemaOptionsFlowHandler) else None
    for entry in hass.config_entries.async_entries(DOMAIN):
        if entry is not editing and entry.options.get(CONF_BOILER) == boiler:
            raise SchemaFlowError("already_used")
    return user_input


class AdaptiveBoilerConfigFlow(SchemaConfigFlowHandler, domain=DOMAIN):
    """Handle setup and options."""

    config_flow = {"user": SchemaFlowFormStep(SETUP, validate_user_input=_validate)}
    options_flow = {"init": SchemaFlowFormStep(OPTIONS, validate_user_input=_validate)}

    def async_config_entry_title(self, options: Mapping[str, Any]) -> str:
        """Return the entry title."""
        return cast(str, options[CONF_NAME])
