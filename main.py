import asyncio

from astrbot.api import AstrBotConfig
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import error_response, json_response, stream_response

from .chart import ChartConfigError, ChartRequest

PLUGIN_NAME = "astrbot_plugin_tja_generator"


class TjaGenerator(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        context.register_web_api(
            f"/{PLUGIN_NAME}/check", self.check, ["GET"], "检查已保存的谱面配置"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/template", self.template, ["GET"], "下载空白 TJA 模板"
        )

    async def _read_request(self) -> ChartRequest:
        return await asyncio.to_thread(
            ChartRequest.from_config,
            self.config,
            self.data_dir,
            self.config.schema["audio_files"]["file_types"],
        )

    async def check(self):
        try:
            chart = await self._read_request()
        except ChartConfigError as exc:
            return json_response(
                {"valid": False, "message": str(exc)},
                headers={"Cache-Control": "no-store"},
            )
        return json_response(
            {
                "valid": True,
                "mode": chart.mode,
                "requirements": chart.requirements,
                "audio_name": chart.audio_name,
                "render_video": chart.render_video,
                "tja": chart.blank_tja(),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def template(self):
        try:
            chart = await self._read_request()
        except ChartConfigError as exc:
            return error_response(str(exc))
        return stream_response(
            iter([chart.blank_tja().encode("utf-8")]),
            content_type="text/plain; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="chart-template.tja"',
                "Cache-Control": "no-store",
            },
        )

    async def terminate(self):
        routes = self.context.registered_web_apis
        routes[:] = [
            entry for entry in routes if entry[1] not in (self.check, self.template)
        ]
