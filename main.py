import asyncio
import time
import uuid
from base64 import b64encode
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.star import Context, Star, StarTools
from astrbot.api.web import (
    PluginUploadFile,
    error_response,
    json_response,
    request,
    stream_response,
)

from .audio_analysis import (
    ANALYSIS_SAMPLE_RATE,
    MAX_AUDIO_BEATS,
    AudioAnalysisError,
    analyze_pcm,
    decode_mono_pcm,
)
from .chart import (
    AUDIO_FILES_FIELD,
    DON_SOUND_FIELD,
    KA_SOUND_FIELD,
    MAX_SONG_BEATS,
    ChartConfigError,
    ChartRequest,
    audio_difficulty_constant,
    audio_filename,
    available_files,
    configured_difficulty_constant,
    file_directory,
    file_reference_prefix,
    migrate_generation_settings,
)
from .chat_audio import (
    MODEL_HELP,
    SONG_HELP,
    USAGE_TEXT,
    ChatAudio,
    ChatAudioError,
    CommandSpec,
    extract_chat_audio,
    extract_command_args,
    has_audio_or_reply,
    parse_tja_command,
)
from .first8 import GenerationOptions
from .generation_limits import GenerationLimits, Limits, run_worker
from .generator import ChartGenerator, InferenceBusyError
from .page_config import apply_page_settings, page_defaults, visible_schema
from .sections import bar_pressures
from .song_source import SongAudio, fetch_song
from .specialists import specialist_for
from .video import VideoRenderError, render_mp4

PLUGIN_NAME = "astrbot_plugin_tja_generator"
HELP_IMAGE = Path(__file__).resolve().parent / "assets" / "tja-help.png"
MAX_AUDIO_BYTES = 500 * 1024 * 1024
MAX_SOUND_BYTES = 20 * 1024 * 1024
CHAT_VIDEO_RETENTION_SECONDS = 600
MAX_CACHED_CHAT_VIDEOS = 24
PAGE_PARAMETERS = {
    "bpm": (float, "BPM"),
    "beats": (int, "总拍数"),
    "difficulty_constant": (float, "难度系数"),
}
FILE_FIELDS = {
    AUDIO_FILES_FIELD: ("参考音频", MAX_AUDIO_BYTES),
    DON_SOUND_FIELD: ("自定义咚音效", MAX_SOUND_BYTES),
    KA_SOUND_FIELD: ("自定义咔音效", MAX_SOUND_BYTES),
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


def _prune_chat_videos(directory: Path) -> None:
    if not directory.exists():
        return
    now = time.time()
    files: list[tuple[float, Path]] = []
    for entry in directory.iterdir():
        if not entry.is_file() or entry.suffix.lower() != ".mp4":
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if now - mtime > CHAT_VIDEO_RETENTION_SECONDS:
            entry.unlink(missing_ok=True)
        else:
            files.append((mtime, entry))
    files.sort(reverse=True)
    for _, stale in files[MAX_CACHED_CHAT_VIDEOS:]:
        stale.unlink(missing_ok=True)


def _save_chat_video(data_dir: Path, payload: bytes) -> Path:
    directory = data_dir.resolve() / "chat_videos"
    directory.mkdir(parents=True, exist_ok=True)
    _prune_chat_videos(directory)
    target = directory / f"tja-{uuid.uuid4().hex[:12]}.mp4"
    target.write_bytes(payload)
    return target


def _callback_api_configured() -> bool:
    try:
        from astrbot.core import astrbot_config

        return bool(astrbot_config.get("callback_api_base"))
    except Exception:  # noqa: BLE001
        return False


class TjaGenerator(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        if migrate_generation_settings(config):
            config.save_config()
        self.data_dir = StarTools.get_data_dir(PLUGIN_NAME)
        self.model = ChartGenerator(self.data_dir)
        self.jobs = GenerationLimits(self.data_dir)
        self.inference_lock = asyncio.Lock()
        self.page_schema = visible_schema(config.schema)
        self.audio_extensions = config.schema[AUDIO_FILES_FIELD]["file_types"]
        self.file_extensions = {
            field: config.schema.get(field, {}).get("file_types", self.audio_extensions)
            for field in FILE_FIELDS
        }
        self.audio_upload_lock = asyncio.Lock()
        self.settings_lock = asyncio.Lock()
        context.register_web_api(
            f"/{PLUGIN_NAME}/models", self.models, ["GET"], "查看 Audio8 版本与离线评分"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/models/switch",
            self.switch_model,
            ["POST"],
            "切换并固定 Audio8 版本",
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/settings",
            self.settings,
            ["GET", "POST"],
            "读取生成页设置或保存插件默认参数",
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/audio", self.upload_audio, ["POST"], "上传参考音频"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/sounds/don",
            self.upload_don_sound,
            ["POST"],
            "上传自定义咚音效",
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/sounds/ka",
            self.upload_ka_sound,
            ["POST"],
            "上传自定义咔音效",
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
        parameters = {**payload, **settings.get("chart", {})}
        if "specialist" in payload:
            parameters["specialist"] = specialist_for(payload["specialist"]).name
        return config, parameters

    async def _read_request(self, config: Mapping, parameters: Mapping) -> ChartRequest:
        return await asyncio.to_thread(
            ChartRequest.from_config,
            config,
            self.data_dir,
            self.audio_extensions,
            parameters=parameters,
        )

    def _list_all_files(self) -> dict[str, list[dict[str, str]]]:
        return {
            field: available_files(self.data_dir, field, self.file_extensions[field])
            for field in FILE_FIELDS
        }

    async def models(self):
        return json_response(
            await asyncio.to_thread(self.model.catalog),
            headers={"Cache-Control": "no-store"},
        )

    async def switch_model(self):
        payload = await request.json(default={})
        if not isinstance(payload, Mapping):
            return error_response("请提交 Audio8 版本和当前版本。")
        try:
            data = await asyncio.to_thread(
                self.model.switch, payload.get("version"), payload.get("expected")
            )
        except ChartConfigError as exc:
            return error_response(str(exc))
        except InferenceBusyError as exc:
            return error_response(str(exc), status_code=409)
        except Exception:  # noqa: BLE001 - ONNX and filesystem errors stay in the server log.
            logger.exception("Audio8 版本切换失败")
            return error_response(
                "模型自检或保存失败，保留当前版本。请检查 AstrBot 日志。",
                status_code=503,
            )
        return json_response(data, headers={"Cache-Control": "no-store"})

    async def settings(self):
        if request.method == "POST":
            payload = await request.json(default={})
            if not isinstance(payload, Mapping) or not payload.get("settings"):
                return error_response("请提交需要保存的参数。")
            async with self.settings_lock:
                return await self._save_defaults(payload)
        try:
            files_by_field = await asyncio.to_thread(self._list_all_files)
        except (ChartConfigError, OSError, RuntimeError):
            logger.warning("无法列出太鼓谱面生成器的音频文件", exc_info=True)
            files_by_field = {field: [] for field in FILE_FIELDS}
        async with self.settings_lock:
            defaults = page_defaults(self.config, self.page_schema)
        return json_response(
            {
                "schema": self.page_schema,
                "settings": defaults,
                "audio": files_by_field[AUDIO_FILES_FIELD],
                "files": files_by_field,
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _save_defaults(self, payload: Mapping):
        current = page_defaults(self.config, self.page_schema)
        if payload.get("expected") != current:
            return error_response(
                "插件默认值已更新，请先重新载入默认值，再保存修改。", status_code=409
            )
        changes = payload["settings"]
        try:
            config = apply_page_settings(self.config, self.page_schema, changes)
            # Validate the two modes independently, including inactive controls.
            parameters = changes.get("chart", {})
            chart = await self._read_request(config, parameters)
            if (
                chart.mode != "audio"
                and "audio_files" in changes
                and config["audio_files"] != []
            ):
                await self._read_request({**config, "input_mode": "audio"}, parameters)
            for mode in ("parameters", "audio"):
                GenerationOptions.from_config(
                    config, replace(chart, mode=mode), parameters=parameters
                )
        except ChartConfigError as exc:
            return error_response(str(exc))

        previous = dict(self.config)
        self.config.update(config)
        try:
            await asyncio.to_thread(self.config.save_config)
        except (OSError, TypeError, ValueError):
            self.config.update(previous)
            logger.exception("保存 TJA 默认参数失败")
            return error_response("保存失败，原默认值已保留。", status_code=503)
        return json_response(
            {
                "settings": page_defaults(self.config, self.page_schema),
                "tja": chart.blank_tja(),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def _upload_file_field(self, field: str):
        label, max_bytes = FILE_FIELDS[field]
        extensions = self.file_extensions[field]
        uploads = (await request.files()).getlist("file")
        if len(uploads) != 1 or not isinstance(uploads[0], PluginUploadFile):
            return error_response(f"请选择一个{label}文件。")
        upload = uploads[0]
        try:
            name = audio_filename(upload.filename or "", extensions)
            if not await upload.read(1):
                raise ChartConfigError(f"{label}必须是非空文件。")
            await upload.seek(0)
            folder = file_directory(self.data_dir, field)
            folder.mkdir(parents=True, exist_ok=True)
            async with self.audio_upload_lock:
                original = folder / name
                destination = original
                suffix = 2
                while destination.exists() or destination.is_symlink():
                    destination = folder / f"{original.stem}-{suffix}{original.suffix}"
                    suffix += 1
                await upload.save(destination, max_bytes=max_bytes)
        except ChartConfigError as exc:
            return error_response(str(exc))
        except ValueError:
            limit_mb = max_bytes // (1024 * 1024)
            return error_response(
                f"{label}超过 {limit_mb} MiB 上传限制。", status_code=413
            )
        except (OSError, RuntimeError):
            logger.exception("太鼓谱面生成器无法保存%s", label)
            return error_response(f"无法保存{label}，请稍后重试。", status_code=503)
        return json_response(
            {
                "name": destination.name,
                "reference": f"{file_reference_prefix(field)}{destination.name}",
            }
        )

    async def upload_audio(self):
        return await self._upload_file_field(AUDIO_FILES_FIELD)

    async def upload_don_sound(self):
        return await self._upload_file_field(DON_SOUND_FIELD)

    async def upload_ka_sound(self):
        return await self._upload_file_field(KA_SOUND_FIELD)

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
            self._page_options(config, chart, parameters, self.model.audio_release)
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

    @staticmethod
    def _page_options(config, chart, parameters, release):
        extended = chart.mode == "audio" and bool(release.sections)
        fit = parameters.get("fit_audio", False)
        if type(fit) is not bool or (fit and not extended):
            raise ChartConfigError("按音频长度取拍数仅用于 R5、R6 和 R7-D 音频配谱。")
        if extended and not fit and chart.beats > MAX_AUDIO_BEATS:
            raise ChartConfigError(
                f"R5、R6 和 R7-D 音频配谱最多支持 {MAX_AUDIO_BEATS} 拍。"
            )
        return GenerationOptions.from_config(
            config, chart, parameters=parameters, allow_extended=extended
        )

    def _prepare_page_request(
        self, config: Mapping, chart: ChartRequest, parameters: Mapping
    ) -> tuple[ChartRequest, GenerationOptions]:
        release = self.model.audio_release
        options = self._page_options(config, chart, parameters, release)
        options = replace(options, specialist=parameters.get("specialist"))
        if chart.mode != "audio" or chart.audio_path is None:
            return chart, options
        options = replace(options, expected_version=release.id)
        fit = parameters.get("fit_audio", False)
        follow = (
            release.adaptive and config.get("model", {}).get("audio_timing") == "auto"
        )
        if not options.auto_sections and not follow and not fit:
            return chart, options
        pcm, truncated = decode_mono_pcm(chart.audio_path)
        beats = chart.beats
        if fit and not follow:
            duration = len(pcm) / ANALYSIS_SAMPLE_RATE + chart.offset
            if not 0 < duration <= MAX_AUDIO_BEATS * 60 / chart.bpm:
                raise ChartConfigError("音频可用时长超出范围，请检查 BPM 和偏移。")
            beats = min(MAX_AUDIO_BEATS, ceil(duration * chart.bpm / 60))
        analysis = analyze_pcm(
            pcm,
            ANALYSIS_SAMPLE_RATE,
            bpm=None if follow else chart.bpm,
            default_bpm=chart.bpm,
            follow_tempo=follow,
            difficulty_constant=options.source_constant,
            fixed_beats=None if fit and follow else beats,
            fixed_offset=None if follow else chart.offset,
            truncated=truncated,
        )
        if follow or fit:
            chart = replace(
                chart,
                beats=analysis.beats,
                bpm=analysis.bpm,
                offset=analysis.offset,
                bar_bpms=analysis.bar_bpms,
                beat_bpms=analysis.beat_bpms,
            )
        if not options.auto_sections:
            return chart, replace(
                options, audio_pcm=pcm, bar_pressures=analysis.bar_pressures
            )
        return chart, replace(
            options,
            audio_pcm=pcm,
            bar_pressures=analysis.bar_pressures,
            bar_styles=analysis.bar_styles,
            bar_subdivisions=analysis.bar_subdivisions,
            bar_rhythm_roles=analysis.bar_rhythm_roles,
            subdivision=max(analysis.bar_subdivisions),
        )

    async def generate(self):
        try:
            with self.jobs.slot(Limits.from_config(self.config)):
                return await self._generate_page()
        except InferenceBusyError as exc:
            return error_response(str(exc), status_code=409)

    async def _generate_page(self):
        try:
            payload = await request.json(default={})
            config, parameters = self._request_settings(payload)
            chart = await self._read_request(config, parameters)
            render_video = payload.get("render_video", chart.render_video)
            if not isinstance(render_video, bool):
                raise ChartConfigError("请选择是否同时导出 MP4。")
            async with self.inference_lock:
                chart, options = await run_worker(
                    self._prepare_page_request, config, chart, parameters
                )
                if (
                    chart.mode == "audio"
                    and payload.get("expected_version", options.expected_version)
                    != options.expected_version
                ):
                    raise InferenceBusyError(
                        "Audio8 版本已变更，请刷新模型版本后再生成。"
                    )
                result = await run_worker(self.model.generate, chart, options)
        except (ChartConfigError, AudioAnalysisError) as exc:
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
        scrolls = tuple(result.pop("hit_scrolls", ()))
        if render_video:
            try:
                default_title = (
                    self.config.schema.get("chart", {})
                    .get("items", {})
                    .get("title", {})
                    .get("default", "练习曲")
                )
                render_chart = replace(
                    chart,
                    model_run=result["model"],
                    model_version=result.get("model_version", ""),
                    hit_scrolls=scrolls,
                    show_title=bool(chart.title and chart.title != default_title),
                    difficulty_constant=options.source_constant,
                    pressure=options.pressure,
                    bar_pressures=bar_pressures(result, options.bar_pressures),
                )
                video = await run_worker(render_mp4, render_chart, bars)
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

    def _build_chat_request(
        self,
        spec: CommandSpec,
        chat_audio: ChatAudio | None,
    ) -> tuple[ChartRequest, GenerationOptions]:
        base_chart = self.config.get("chart")
        base_model = self.config.get("model")
        base_sampling = self.config.get("sampling")
        chart_cfg = dict(base_chart) if isinstance(base_chart, Mapping) else {}
        model_cfg = dict(base_model) if isinstance(base_model, Mapping) else {}
        sampling_cfg = dict(base_sampling) if isinstance(base_sampling, Mapping) else {}

        if spec.course is not None:
            chart_cfg["course"] = spec.course
        if spec.level is not None:
            chart_cfg["level"] = spec.level
        if spec.difficulty_constant is not None:
            chart_cfg["difficulty_constant"] = spec.difficulty_constant
        if spec.custom_title is not None:
            chart_cfg["title"] = spec.custom_title
        show_title = spec.custom_title is not None

        if chat_audio is None:
            if spec.bpm is not None:
                chart_cfg["bpm"] = spec.bpm
            request_config = {
                **self.config,
                "input_mode": "parameters",
                "render_video": True,
                "chart": chart_cfg,
                "model": model_cfg,
                "sampling": sampling_cfg,
            }
            chart = ChartRequest.from_config(
                request_config, self.data_dir, self.audio_extensions
            )
            options = GenerationOptions.from_config(
                request_config,
                chart,
                allowed_subdivisions=spec.base_subdivisions,
            )
            chart = replace(
                chart,
                show_title=show_title,
                difficulty_constant=options.source_constant,
                pressure=options.pressure,
                bar_pressures=options.bar_pressures,
                bar_bpms=(chart.bpm,) * chart.measures,
            )
            return chart, replace(options, specialist=spec.specialist)

        # Detect the clock and section grids on the same audio that Audio8 will use.
        release = self.model.audio_release
        if spec.big_style is not None:
            if not release.adaptive:
                raise ChartConfigError(
                    "大饼风格仅适用于 Audio8 R4～R7-D。请先切换版本或去掉大饼参数。"
                )
            model_cfg["audio_big"] = spec.big_style
        raw_default_bpm = chart_cfg.get("bpm", 160.0)
        fallback_bpm = (
            float(raw_default_bpm)
            if type(raw_default_bpm) in (int, float)
            and isfinite(float(raw_default_bpm))
            and 120.0 <= float(raw_default_bpm) <= 240.0
            else 160.0
        )
        effective_const = audio_difficulty_constant(
            configured_difficulty_constant(chart_cfg, model_cfg), chart_cfg.get("level")
        )
        song = chat_audio if isinstance(chat_audio, SongAudio) else None
        pcm, truncated = (song.pcm, False) if song else decode_mono_pcm(chat_audio.path)
        analysis = analyze_pcm(
            pcm,
            ANALYSIS_SAMPLE_RATE,
            max_beats=MAX_SONG_BEATS if song else MAX_AUDIO_BEATS,
            bpm=spec.bpm,
            follow_tempo=release.adaptive,
            default_bpm=fallback_bpm,
            difficulty_constant=effective_const,
            truncated=truncated,
        )
        chart_cfg["bpm"] = analysis.bpm
        chart_cfg["offset"] = analysis.offset
        chart_cfg["beats"] = analysis.beats
        if spec.custom_title is None and chat_audio.title_hint:
            chart_cfg["title"] = chat_audio.title_hint

        model_cfg["pressure"] = analysis.bar_pressures[0]
        if spec.style is not None:
            model_cfg["audio_style"] = spec.style
        if spec.temperature is not None:
            sampling_cfg["audio_temperature"] = spec.temperature
        model_cfg["subdivision"] = "auto"

        request_config = {
            **self.config,
            "input_mode": "parameters",
            "render_video": True,
            "chart": chart_cfg,
            "model": model_cfg,
            "sampling": sampling_cfg,
        }
        base_request = ChartRequest.from_config(
            request_config,
            self.data_dir,
            self.audio_extensions,
            song_duration=song.duration if song else None,
        )
        chart = replace(
            base_request,
            mode="audio",
            audio_name=chat_audio.name,
            audio_path=chat_audio.path,
            show_title=show_title or song is not None,
            song_start=song.start if song else 0,
            difficulty_constant=effective_const,
            pressure=analysis.bar_pressures[0],
            bar_pressures=analysis.bar_pressures,
            bar_bpms=analysis.bar_bpms,
            beat_bpms=analysis.beat_bpms,
        )
        options = GenerationOptions.from_config(
            request_config,
            chart,
            allow_extended=True,
            bar_pressures=analysis.bar_pressures,
            bar_styles=analysis.bar_styles,
            bar_subdivisions=analysis.bar_subdivisions,
            bar_rhythm_roles=analysis.bar_rhythm_roles,
            allowed_subdivisions=spec.base_subdivisions,
        )
        return chart, replace(
            options,
            audio_pcm=pcm,
            specialist=spec.specialist,
            expected_version=release.id,
            require_audio_controls=spec.style is not None
            or spec.temperature is not None,
        )

    async def _notify(self, event: AstrMessageEvent, text: str) -> None:
        try:
            await asyncio.wait_for(
                event.send(MessageChain([Comp.Plain(text)])), timeout=5
            )
        except Exception:  # noqa: BLE001
            logger.warning("发送谱面生成提示失败，继续制谱。")

    async def _generate_chat(
        self,
        event: AstrMessageEvent,
        chart: ChartRequest,
        options: GenerationOptions,
        notice_text: str,
    ) -> dict:
        loop = asyncio.get_running_loop()
        notice = None

        def on_start() -> None:
            # The inference thread holds the model lock. Send on the event loop.
            nonlocal notice
            notice = asyncio.run_coroutine_threadsafe(
                self._notify(event, notice_text), loop
            )

        try:
            return await run_worker(
                self.model.generate, chart, options, on_start=on_start
            )
        finally:
            if notice is not None:
                await asyncio.wrap_future(notice)

    async def _send_help_image(self, event: AstrMessageEvent) -> bool:
        try:
            data = await asyncio.to_thread(HELP_IMAGE.read_bytes)
            await event.send(
                MessageChain(
                    [
                        Comp.Image.fromBytes(data),
                        Comp.Plain(f"\n{SONG_HELP}\n{MODEL_HELP}"),
                    ]
                )
            )
            return True
        except Exception:  # noqa: BLE001
            logger.exception("发送太鼓谱面帮助图失败，改用文字帮助")
            return False

    async def _send_video(
        self, event: AstrMessageEvent, video_path: Path, video_bytes: bytes
    ) -> None:
        primary = MessageChain([Comp.Video.fromFileSystem(path=str(video_path))])
        try:
            await event.send(primary)
            return
        except Exception as exc:
            if _callback_api_configured() or not hasattr(Comp.Video, "fromBase64"):
                raise
            logger.warning("文件路径发送谱面视频失败，尝试以 Base64 重试：%s", exc)
        fallback = MessageChain(
            [Comp.Video.fromBase64(b64encode(video_bytes).decode("ascii"))]
        )
        await event.send(fallback)

    async def _render_chat(self, event, spec: CommandSpec, audio: ChatAudio | None):
        notice = "已开始生成谱面视频，请稍候。"
        if isinstance(audio, SongAudio):
            if audio.full:
                scope = "整首"
            else:
                minutes, seconds = divmod(audio.start, 60)
                kind = "试听片段" if audio.preview else "推荐片段"
                scope = (
                    f"{kind}，从 {minutes}:{seconds:02d} 开始，共 {audio.duration:g} 秒"
                )
            notice = f"《{audio.title_hint}》{scope}。{notice}"
        # Serialize the memory-intensive analysis and shared ONNX session. Admitted
        # jobs can continue to download or render while the model is busy.
        async with self.inference_lock:
            chart, options = await run_worker(self._build_chat_request, spec, audio)
            result = await self._generate_chat(event, chart, options, notice)
        del options
        render_chart = replace(
            chart,
            model_run=result["model"],
            model_version=result.get("model_version", ""),
            hit_scrolls=tuple(result.get("hit_scrolls", ())),
            bar_pressures=bar_pressures(result, chart.bar_pressures),
        )
        payload = await run_worker(
            render_mp4, render_chart, result["bars"], for_chat=True
        )
        path = await run_worker(_save_chat_video, self.data_dir, payload)
        return path, payload

    async def _chat_job(self, event: AstrMessageEvent, raw_args: str, limits: Limits):
        with TemporaryDirectory(prefix="tja-chat-") as directory:
            folder = Path(directory)
            audio = await extract_chat_audio(event, folder, command_args=raw_args)
            if not raw_args and audio is None:
                return None if await self._send_help_image(event) else USAGE_TEXT

            spec = parse_tja_command(raw_args, has_audio=audio is not None)
            reservation = (
                self.jobs.song(event, limits, clip_only=spec.clip_only)
                if spec.song_query
                else nullcontext()
            )
            with reservation as plan:
                if plan:
                    if plan.notice:
                        await self._notify(event, plan.notice)
                    audio = await fetch_song(spec.song_query, folder, plan.clip_seconds)
                path, payload = await self._render_chat(event, spec, audio)
                try:
                    await self._send_video(event, path, payload)
                except Exception:  # noqa: BLE001
                    logger.exception("发送太鼓谱面视频失败")
                    return "谱面视频已生成，但发送失败，请稍后重试。"
                if plan and isinstance(audio, SongAudio) and audio.full:
                    try:
                        await self.jobs.complete(plan)
                    except OSError:
                        logger.warning("整首冷却写入失败，本次冷却仅在内存中生效。")
        return None

    @filter.command("tja", alias={"TJA"})
    async def cmd_tja(self, event: AstrMessageEvent):
        """发 /tja 歌名 自动生成整首或片段，引用音频发 /tja 配谱，/tja <BPM> 生成练习谱。"""
        event.stop_event()
        raw_args = extract_command_args(getattr(event, "message_str", "") or "")
        if raw_args.casefold() in {"help", "帮助"} or (
            not raw_args and not has_audio_or_reply(event)
        ):
            if not await self._send_help_image(event):
                yield event.plain_result(USAGE_TEXT)
            return

        limits = Limits.from_config(self.config)
        try:
            with self.jobs.slot(limits):
                error = await self._chat_job(event, raw_args, limits)
        except (
            ChatAudioError,
            AudioAnalysisError,
            ChartConfigError,
            InferenceBusyError,
            VideoRenderError,
        ) as exc:
            error = str(exc)
        except ImportError:
            logger.exception("太鼓谱面模型依赖加载失败")
            error = "模型依赖加载失败，请确认插件依赖 ONNX Runtime 和 NumPy 已安装。"
        except Exception:  # noqa: BLE001
            logger.exception("群聊生成太鼓谱面视频失败")
            error = "谱面视频生成失败，请查看 AstrBot 日志。"
        if error:
            yield event.plain_result(error)

    async def terminate(self):
        routes = self.context.registered_web_apis
        handlers = (
            self.settings,
            self.models,
            self.switch_model,
            self.upload_audio,
            self.upload_don_sound,
            self.upload_ka_sound,
            self.check,
            self.template,
            self.generate,
        )
        routes[:] = [entry for entry in routes if entry[1] not in handlers]
