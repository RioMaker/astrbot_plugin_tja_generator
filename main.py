import asyncio
from base64 import b64encode
from collections.abc import Mapping
from math import isfinite

from astrbot.api import AstrBotConfig, logger
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import (
    PluginUploadFile,
    error_response,
    json_response,
    request,
    stream_response,
)

from .chart import (
    AUDIO_REFERENCE_PREFIX,
    ChartConfigError,
    ChartRequest,
    audio_directory,
    audio_filename,
    available_audio,
    migrate_generation_settings,
)
from .first8 import FirstEightModel, GenerationOptions, InferenceBusyError
from .page_config import apply_page_settings, page_defaults, visible_schema
from .video import VideoRenderError, render_mp4

PLUGIN_NAME = "astrbot_plugin_tja_generator"
MAX_AUDIO_BYTES = 500 * 1024 * 1024
PAGE_PARAMETERS = {
    "bpm": (float, "BPM"),
    "beats": (int, "总拍数"),
    "difficulty_constant": (float, "难度系数"),
}


def _query_parameters() -> dict[str, int | float]:
    parameters = {}
    for key, (parse, label) in PAGE_PARAMETERS.items():
        value = request.query.get(key)
        if value is None:
            continue
        try:
            parameters[key] = parse(value)
        except ValueError as exc:
            raise ChartConfigError(f"{label}需要填写有效数值。") from exc
    return parameters


class TjaGenerator(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        if migrate_generation_settings(config):
            config.save_config()
        self.data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        self.model = FirstEightModel()
        self.page_schema = visible_schema(config.schema)
        self.audio_extensions = config.schema["audio_files"]["file_types"]
        self.audio_upload_lock = asyncio.Lock()
        context.register_web_api(
            f"/{PLUGIN_NAME}/settings",
            self.settings,
            ["GET"],
            "读取生成页参数和参考音频",
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/audio", self.upload_audio, ["POST"], "上传参考音频"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/check", self.check, ["GET", "POST"], "检查本次谱面参数"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/template", self.template, ["GET"], "下载空白 TJA 模板"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/generate", self.generate, ["POST"], "生成 TJA 谱面"
        )

    def _page_defaults(self) -> dict[str, int | float]:
        chart = self.config.get("chart", {})
        if not isinstance(chart, Mapping):
            return {}
        defaults = {}
        for key in PAGE_PARAMETERS:
            value = chart.get(key)
            if type(value) is int or (type(value) is float and isfinite(value)):
                defaults[key] = value
        return defaults

    def _request_settings(self, payload: object) -> tuple[Mapping, Mapping]:
        if not isinstance(payload, Mapping):
            raise ChartConfigError("本次输出需要使用 JSON 对象。")
        settings = payload.get("settings", {})
        config = apply_page_settings(self.config, self.page_schema, settings)
        return config, {**payload, **settings.get("chart", {})}

    async def _read_request(self, config: Mapping, parameters: Mapping) -> ChartRequest:
        return await asyncio.to_thread(
            ChartRequest.from_config,
            config,
            self.data_dir,
            self.audio_extensions,
            parameters=parameters,
        )

    async def settings(self):
        try:
            audio = await asyncio.to_thread(
                available_audio, self.data_dir, self.audio_extensions
            )
        except (ChartConfigError, OSError, RuntimeError):
            logger.warning("无法列出太鼓谱面生成器的参考音频", exc_info=True)
            audio = []
        return json_response(
            {
                "schema": self.page_schema,
                "settings": page_defaults(self.config, self.page_schema),
                "audio": audio,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def upload_audio(self):
        uploads = (await request.files()).getlist("file")
        if len(uploads) != 1 or not isinstance(uploads[0], PluginUploadFile):
            return error_response("请选择一个参考音频。")
        upload = uploads[0]
        try:
            name = audio_filename(upload.filename or "", self.audio_extensions)
            if not await upload.read(1):
                raise ChartConfigError("参考音频必须是非空文件。")
            await upload.seek(0)
            folder = audio_directory(self.data_dir)
            folder.mkdir(parents=True, exist_ok=True)
            async with self.audio_upload_lock:
                original = folder / name
                destination = original
                suffix = 2
                while destination.exists() or destination.is_symlink():
                    destination = folder / f"{original.stem}-{suffix}{original.suffix}"
                    suffix += 1
                await upload.save(destination, max_bytes=MAX_AUDIO_BYTES)
        except ChartConfigError as exc:
            return error_response(str(exc))
        except ValueError:
            return error_response("参考音频超过 500 MiB 上传限制。", status_code=413)
        except (OSError, RuntimeError):
            logger.exception("太鼓谱面生成器无法保存参考音频")
            return error_response("无法保存参考音频，请稍后重试。", status_code=503)
        return json_response(
            {
                "name": destination.name,
                "reference": f"{AUDIO_REFERENCE_PREFIX}{destination.name}",
            }
        )

    async def check(self):
        defaults = {
            "defaults": self._page_defaults(),
            "render_video": self.config.get("render_video") is True,
        }
        try:
            if request.method == "POST":
                payload = await request.json(default={})
                config, parameters = self._request_settings(payload)
            else:
                config, parameters = self.config, _query_parameters()
            chart = await self._read_request(config, parameters)
        except ChartConfigError as exc:
            return json_response(
                {**defaults, "valid": False, "message": str(exc)},
                headers={"Cache-Control": "no-store"},
            )
        generation_error = ""
        try:
            GenerationOptions.from_config(config, chart, parameters=parameters)
        except ChartConfigError as exc:
            generation_error = str(exc)
        return json_response(
            {
                **defaults,
                "valid": True,
                "mode": chart.mode,
                "requirements": chart.requirements,
                "audio_name": chart.audio_name,
                "tja": chart.blank_tja(),
                "generation_error": generation_error,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def template(self):
        try:
            chart = await self._read_request(self.config, _query_parameters())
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

    async def generate(self):
        try:
            payload = await request.json(default={})
            config, parameters = self._request_settings(payload)
            chart = await self._read_request(config, parameters)
            render_video = payload.get("render_video", chart.render_video)
            if not isinstance(render_video, bool):
                raise ChartConfigError("请选择是否同时导出 MP4。")
            options = GenerationOptions.from_config(
                config, chart, parameters=parameters
            )
            result = await asyncio.to_thread(self.model.generate, chart, options)
        except ChartConfigError as exc:
            return error_response(str(exc))
        except InferenceBusyError as exc:
            return error_response(str(exc), status_code=409)
        except ImportError:
            logger.exception("太鼓谱面模型依赖加载失败")
            return error_response(
                "模型依赖加载失败，请确认插件依赖 ONNX Runtime 和 NumPy 已安装。",
                status_code=503,
            )
        except Exception:  # noqa: BLE001 - ONNX errors are logged at the Web API boundary.
            logger.exception("太鼓谱面生成失败")
            return error_response(
                "模型加载或推理失败，请查看 AstrBot 日志。", status_code=503
            )

        bars = result.pop("bars")
        if render_video:
            try:
                video = await asyncio.to_thread(render_mp4, chart, bars)
                result["video_mp4"] = b64encode(video).decode("ascii")
            except VideoRenderError as exc:
                result["video_error"] = str(exc)
            except Exception:  # noqa: BLE001 - TJA downloads remain available after a video error.
                logger.exception("太鼓谱面视频生成失败")
                result["video_error"] = (
                    "MP4 生成失败。请检查参考音频和服务端 FFmpeg（需支持 H.264/AAC），"
                    "详情见 AstrBot 日志。"
                )
        return json_response(result, headers={"Cache-Control": "no-store"})

    async def terminate(self):
        routes = self.context.registered_web_apis
        handlers = (
            self.settings,
            self.upload_audio,
            self.check,
            self.template,
            self.generate,
        )
        routes[:] = [entry for entry in routes if entry[1] not in handlers]
