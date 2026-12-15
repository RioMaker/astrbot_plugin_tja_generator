from collections.abc import Mapping
from math import isfinite

from .chart import ChartConfigError


def visible_schema(schema: Mapping) -> dict:
    return {
        key: dict(field, items=visible_schema(field["items"]))
        if field["type"] == "object"
        else field
        for key, field in schema.items()
        # Limit and exemption settings belong to the plugin gear, never a job.
        if key != "generation" and not field.get("invisible")
    }


def page_defaults(config: Mapping, schema: Mapping) -> dict:
    defaults = {}
    for key, field in schema.items():
        value = config.get(key, field.get("default"))
        if field["type"] == "object":
            nested = value if isinstance(value, Mapping) else {}
            defaults[key] = page_defaults(nested, field["items"])
        elif field["type"] == "file":
            files = value if isinstance(value, list) else []
            defaults[key] = [name for name in files if isinstance(name, str)]
        elif type(value) in (str, int, bool) or (
            type(value) is float and isfinite(value)
        ):
            defaults[key] = value
        else:
            defaults[key] = None
    return defaults


def apply_page_settings(config: Mapping, schema: Mapping, settings: object) -> dict:
    if not isinstance(settings, Mapping):
        raise ChartConfigError("本次参数需要使用 JSON 对象。")

    merged = dict(config)
    for key, value in settings.items():
        field = schema.get(key)
        if field is None:
            raise ChartConfigError("本次参数包含页面上不可用的配置项。")
        if field["type"] == "object":
            prior = config.get(key)
            value = apply_page_settings(
                prior if isinstance(prior, Mapping) else {}, field["items"], value
            )
        elif field["type"] == "file" and not isinstance(value, list):
            raise ChartConfigError(f"请重新选择{field['description']}。")
        elif "options" in field and value not in field["options"]:
            raise ChartConfigError(f"请从列表中选择{field['description']}。")
        merged[key] = value
    return merged
