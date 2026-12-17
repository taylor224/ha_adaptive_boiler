"""Constants for the adaptive boiler integration."""

DOMAIN = "adaptive_boiler"

CONF_BOILER = "boiler"
CONF_OUTDOOR = "outdoor"
CONF_INDOOR = "indoor"
CONF_VALVE = "valve"
CONF_HYSTERESIS = "hysteresis"
CONF_STEP = "setpoint_step"
CONF_MIN_RUN = "min_run"
CONF_NIGHT_START = "night_start"
CONF_NIGHT_END = "night_end"
CONF_NIGHT_DROP = "night_drop"

SWITCH_DOMAINS = ("switch", "input_boolean")

DEFAULT_HYSTERESIS = 0.5
DEFAULT_STEP = 0.5
DEFAULT_MIN_RUN = 15
DEFAULT_TARGET = 22.0
DEFAULT_NIGHT_DROP = 1.0

PRESET_SMART = "smart"
PRESET_BASIC = "basic"
