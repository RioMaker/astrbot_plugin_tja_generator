"""Select the generator from the request, with one inference slot per plugin."""

from threading import Lock

from .audio8 import AudioEightModel
from .chart import ChartRequest
from .first8 import FirstEightModel, GenerationOptions


class InferenceBusyError(RuntimeError):
    """Another request is already using this model instance."""


class ChartGenerator:
    def __init__(self):
        self._lock = Lock()
        self._audio = AudioEightModel()
        self._parameters = FirstEightModel()

    def generate(self, chart: ChartRequest, options: GenerationOptions) -> dict:
        if not self._lock.acquire(blocking=False):
            raise InferenceBusyError("正在生成另一份谱面，请稍后再试。")
        try:
            model = self._audio if chart.mode == "audio" else self._parameters
            return model.generate(chart, options)
        finally:
            self._lock.release()
