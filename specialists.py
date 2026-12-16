"""Request-only models. Never resolve a chat argument through Audio8 releases."""

from .chart import ChartConfigError
from .mayoi import Mayoi
from .overtake import Overtake
from .swift32 import Swift32

# Register one active implementation per name. Old spellings select that same
# implementation, never a version chosen by the caller.
SPECIALISTS = (Swift32, Overtake, Mayoi)


def specialist_for(value: object):
    if isinstance(value, str):
        for model in SPECIALISTS:
            if value.casefold() in (model.name.casefold(), *model.aliases):
                return model
    names = "、".join(model.name for model in SPECIALISTS)
    raise ChartConfigError(
        f"只能指定特化模型（{names}）。省略模型参数即可使用默认路线，主模型版本由管理员设置。"
    )


def specialist_catalog():
    return [
        {
            "code": m.name,  # Selection value for existing WebUI clients.
            "name": m.name,
            "version": m.version,
            "description": m.description,
            "run": m.run,
            "sha256": m.sha256,
            "standalone": m is Mayoi,
        }
        for m in SPECIALISTS
    ]
