import asyncio
import subprocess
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
    ChatAudio,
    ChatAudioError,
    ChatChart,
    CommandSpec,
    CommandUsageError,
    audio_message_id,
    extract_chat_audio,
    extract_command_args,
    has_audio_or_reply,
    parse_tja_command,
    parse_tja_export,
)
from .first8 import GenerationOptions
from .generation_limits import GenerationLimits, Limits, run_worker
from .generator import ChartGenerator, InferenceBusyError
from .history import ChartHistory, InvalidRecordNumber, archive_limit, chat_scope
from .page_config import apply_page_settings, page_defaults, visible_schema
from .sections import bar_pressures
from .song_source import SongAudio, fetch_song
from .specialists import Mayoi, specialist_for
from .tja_import import load_chart
from .video import VideoRenderError, reference_audio_gain, render_mp4

PLUGIN_NAME = "astrbot_plugin_tja_generator"
HELP_IMAGE = Path(__file__).resolve().parent / "assets" / "tja-help.png"
USAGE_HINT = "指令格式有误，请发送 /tja 帮助 查看用法。"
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
        self.history = ChartHistory(self.data_dir, archive_limit(config))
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
        context.register_web_api(
            f"/{PLUGIN_NAME}/history", self.records, ["GET"], "查看生成记录与原始 TJA"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/history/audio", self.record_audio, ["GET"], "下载存档配乐"
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/history/render",
            self.render_record,
            ["POST"],
            "重渲染存档谱面",
        )
        context.register_web_api(
            f"/{PLUGIN_NAME}/history/limit",
            self.set_history_limit,
            ["POST"],
            "调整存档空间上限",
        )

    async def initialize(self):
        try:
            await run_worker(self.history.set_limit, archive_limit(self.config))
        except (OSError, RuntimeError, ChartConfigError):
            logger.warning("启动时清理 TJA 配乐缓存失败", exc_info=True)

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
        if payload.get("audio_version"):
            parameters["audio_version"] = self.model.resolve_audio_release(
                payload["audio_version"]
            ).id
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
            release = self.model.resolve_audio_release(
                parameters.get("audio_version") or None
            )
            self._page_options(config, chart, parameters, release)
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
        specialist = parameters.get("specialist")
        extended = chart.mode == "audio" and (
            specialist == Mayoi.name or bool(release.sections) or bool(release.joint)
        )
        fit = parameters.get("fit_audio", False)
        if type(fit) is not bool or (fit and not extended):
            raise ChartConfigError(
                "按音频长度取拍数仅用于 Audio8 R5～R10 或里魔宵月音频配谱。"
            )
        if extended and not fit and chart.beats > MAX_AUDIO_BEATS:
            raise ChartConfigError(
                f"按音频配谱时，手动填写的拍数不能超过 {MAX_AUDIO_BEATS} 拍。"
            )
        return GenerationOptions.from_config(
            config,
            chart,
            parameters=parameters,
            allow_extended=extended,
            specialist=specialist,
        )

    def _prepare_page_request(
        self, config: Mapping, chart: ChartRequest, parameters: Mapping
    ) -> tuple[ChartRequest, GenerationOptions]:
        audio_version = parameters.get("audio_version") or None
        release = self.model.resolve_audio_release(audio_version)
        options = self._page_options(config, chart, parameters, release)
        if chart.mode != "audio" or chart.audio_path is None:
            return chart, options
        options = replace(
            options,
            audio_version=audio_version,
            expected_version=None if audio_version else release.id,
        )
        fit = parameters.get("fit_audio", False)
        follow = (options.specialist == Mayoi.name or release.adaptive) and config.get(
            "model", {}
        ).get("audio_timing") == "auto"
        if (
            not options.auto_sections
            and not follow
            and not fit
            and options.specialist != Mayoi.name
        ):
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

    async def records(self):
        try:
            key = request.query.get("id")
            if key is None:
                data = await run_worker(self.history.page, request.query.get("page", 1))
            else:
                data = {"tja": await run_worker(self.history.tja, key)}
        except ChartConfigError as exc:
            return error_response(str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("读取 TJA 生成记录失败")
            return error_response("无法读取生成记录，请刷新后重试。", status_code=404)
        return json_response(data, headers={"Cache-Control": "no-store"})

    async def set_history_limit(self):
        payload = await request.json(default={})
        limit = payload.get("limit_mb") if isinstance(payload, Mapping) else None
        if type(limit) is not int or not 1 <= limit <= 1048576:
            return error_response("存档上限应为 1～1048576 MiB 的整数。")
        async with self.settings_lock:
            if payload.get("expected") != archive_limit(self.config):
                return error_response("空间上限已更改，请刷新后重试。", status_code=409)
            previous = self.config.get("generation", {})
            self.config["generation"] = {**previous, "history_limit_mb": limit}
            try:
                await run_worker(self.config.save_config)
            except Exception:  # noqa: BLE001
                self.config["generation"] = previous
                logger.exception("保存 TJA 空间上限失败")
                return error_response("保存失败，未清理配乐。", status_code=503)
            try:
                storage = await run_worker(self.history.set_limit, limit)
            except (OSError, RuntimeError, ChartConfigError):
                logger.exception("按新上限清理 TJA 配乐失败")
                return error_response(
                    "已保存上限，但清理失败，请检查数据目录。", status_code=503
                )
        return json_response(storage, headers={"Cache-Control": "no-store"})

    async def record_audio(self):
        try:
            stream, suffix = await run_worker(
                self.history.audio, request.query.get("id")
            )
        except ChartConfigError as exc:
            return error_response(str(exc))
        except Exception:  # noqa: BLE001
            return error_response("无法读取存档配乐。", status_code=404)

        def chunks():
            with stream:
                yield from iter(lambda: stream.read(256 * 1024), b"")

        return stream_response(
            chunks(),
            content_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="recording{suffix}"',
                "Cache-Control": "no-store",
            },
        )

    async def render_record(self):
        payload = await request.json(default={})
        if not isinstance(payload, Mapping):
            return error_response("请选择要重渲染的生成记录。")
        try:
            with (
                self.jobs.slot(Limits.from_config(self.config)),
                TemporaryDirectory() as temp,
            ):
                replay = await run_worker(
                    self.history.restore, payload.get("id"), Path(temp)
                )
                video = await run_worker(
                    render_mp4,
                    replay.chart,
                    replay.bars,
                    for_chat=replay.source != "page",
                )
        except InferenceBusyError as exc:
            return error_response(str(exc), status_code=409)
        except (ChartConfigError, VideoRenderError) as exc:
            return error_response(str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("重渲染存档谱面失败")
            return error_response("重渲染失败，请检查存档和 FFmpeg。", status_code=503)
        return json_response(
            {
                "video_mp4": b64encode(video).decode("ascii"),
                "drums_only": replay.chart.audio_path is None,
            },
            headers={"Cache-Control": "no-store"},
        )

    def _generate_record(
        self, chart, options, source, *, scope="", message_id="", on_start=None
    ):
        # Finish saving even if the caller disconnects during inference. The
        # enclosing run_worker keeps temporary inputs alive until this returns.
        result = self.model.generate(chart, options, on_start=on_start)
        if source == "page":
            default_title = (
                self.config.schema.get("chart", {})
                .get("items", {})
                .get("title", {})
                .get("default", "练习曲")
            )
            chart = replace(
                chart,
                show_title=bool(chart.title and chart.title != default_title),
                difficulty_constant=options.source_constant,
                pressure=options.pressure,
                bar_pressures=options.bar_pressures,
            )
        render_chart = replace(
            chart,
            model_run=result["model"],
            model_version=result.get("model_version", ""),
            hit_scrolls=tuple(result.get("hit_scrolls", ())),
            meter_units=tuple(result.get("meter_units", ())),
            bar_pressures=bar_pressures(result, chart.bar_pressures),
        )
        generation = self.config.get("generation", {})
        if not isinstance(generation, Mapping):
            generation = {}
        keep_audio = True
        if source == "song":
            keep_audio = generation.get("archive_song_audio") is True
        elif source != "page":
            keep_audio = generation.get("archive_chat_audio", True) is True
        try:
            warning = self.history.save(
                render_chart,
                result,
                source,
                keep_audio=keep_audio,
                scope=scope,
                message_id=message_id,
            )
            if warning:
                result["archive_error"] = warning
                logger.warning(warning)
        except Exception:  # noqa: BLE001 - still deliver the generated TJA/video
            logger.exception("保存 TJA 生成记录失败")
            result["archive_error"] = (
                "本次谱面存档失败，请管理员检查数据目录和磁盘空间。"
            )
        return render_chart, result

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
                    and options.specialist != Mayoi.name
                    and options.audio_version is None
                    and payload.get("expected_version", options.expected_version)
                    != options.expected_version
                ):
                    raise InferenceBusyError(
                        "Audio8 版本已变更，请刷新模型版本后再生成。"
                    )
                render_chart, result = await run_worker(
                    self._generate_record, chart, options, "page"
                )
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
        result.pop("hit_scrolls", None)
        if render_video:
            try:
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
                specialist=spec.specialist,
            )
            chart = replace(
                chart,
                show_title=show_title,
                difficulty_constant=options.source_constant,
                pressure=options.pressure,
                bar_pressures=options.bar_pressures,
                bar_bpms=(chart.bpm,) * chart.measures,
            )
            return chart, options

        # Detect the clock and section grids on the same audio that Audio8 will use.
        release = self.model.resolve_audio_release(spec.audio_version)
        if spec.big_style is not None:
            if not release.adaptive:
                raise ChartConfigError(
                    "大饼风格仅适用于 Audio8 R4～R10。请去掉大饼参数或联系管理员切换版本。"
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
            follow_tempo=spec.specialist == Mayoi.name or release.adaptive,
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
            reference_gain=(
                1.0 if song else reference_audio_gain(pcm, ANALYSIS_SAMPLE_RATE)
            ),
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
            specialist=spec.specialist,
        )
        return chart, replace(
            options,
            audio_pcm=pcm,
            audio_version=spec.audio_version,
            expected_version=None if spec.audio_version else release.id,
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
        source: str,
    ) -> tuple[ChartRequest, dict]:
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
                self._generate_record,
                chart,
                options,
                source,
                scope=chat_scope(event),
                message_id=audio_message_id(event)
                if source in ("record", "file")
                else "",
                on_start=on_start,
            )
        finally:
            if notice is not None:
                await asyncio.wrap_future(notice)

    async def _send_help_image(self, event: AstrMessageEvent) -> str | None:
        try:
            data = await asyncio.to_thread(HELP_IMAGE.read_bytes)
            await event.send(MessageChain([Comp.Image.fromBytes(data)]))
            return None
        except Exception:  # noqa: BLE001
            logger.exception("发送太鼓谱面帮助图失败")
            return "帮助图发送失败，请稍后再试。"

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
        if spec.audio_version:
            release = self.model.resolve_audio_release(spec.audio_version)
            notice = f"【{release.name}】{notice}"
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
            render_chart, result = await self._generate_chat(
                event,
                chart,
                options,
                notice,
                audio.source_kind if audio else "practice",
            )
        del options
        if result.get("archive_error"):
            await self._notify(event, result["archive_error"])
        payload = await run_worker(
            render_mp4, render_chart, result["bars"], for_chat=True
        )
        path = await run_worker(_save_chat_video, self.data_dir, payload)
        return path, payload

    async def _import_video(self, event, source, args, folder):
        base = ChartRequest.from_config(
            {**self.config, "input_mode": "parameters"},
            self.data_dir,
            self.audio_extensions,
        )
        chart, notice = await run_worker(load_chart, source, args, base)
        await self._notify(event, notice)
        try:
            payload = await run_worker(
                render_mp4, chart, chart.timeline.bars, for_chat=True
            )
        except subprocess.CalledProcessError as exc:
            raise VideoRenderError("原谱视频编码失败，请检查谱面和配乐。") from exc
        # Imports are transient, including the MP4 handed to the chat adapter.
        path = folder / "preview.mp4"
        await run_worker(path.write_bytes, payload)
        try:
            await self._send_video(event, path, payload)
        except Exception:  # noqa: BLE001
            logger.exception("发送导入谱面视频失败")
            return "谱面视频已生成，但发送失败，请稍后重试。"
        return None

    async def _chat_job(self, event: AstrMessageEvent, raw_args: str, limits: Limits):
        with TemporaryDirectory(prefix="tja-chat-") as directory:
            folder = Path(directory)
            audio = await extract_chat_audio(
                event, folder, command_args=raw_args, allow_chart=True
            )
            if isinstance(audio, ChatChart):
                return await self._import_video(event, audio, raw_args, folder)
            if not raw_args and audio is None:
                return await self._send_help_image(event)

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
        """按歌名、引用音频或 BPM 制谱，也可引用谱包播放原谱。发 /tja help 查看用法。"""
        event.stop_event()
        raw_args = extract_command_args(getattr(event, "message_str", "") or "")
        if raw_args.casefold() in {"help", "帮助"} or (
            not raw_args and not has_audio_or_reply(event)
        ):
            error = await self._send_help_image(event)
            if error:
                yield event.plain_result(error)
            return

        limits = Limits.from_config(self.config)
        try:
            with self.jobs.slot(limits):
                error = await self._chat_job(event, raw_args, limits)
        except CommandUsageError:
            error = USAGE_HINT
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

    @staticmethod
    def _record_lines(items) -> str:
        lines = []
        for item in items:
            title = item["title"][:48]
            sound = (
                "配乐已存"
                if item["has_audio"]
                else ("配乐待取" if item["audio_name"] else "纯鼓点")
            )
            lines.append(
                f"#{item['id']} {title} · {item['course']}★{item['level']} "
                f"· {item['bpm']:g} BPM · {item['hits']} 打 · {sound}"
            )
        return "\n".join(lines)

    @filter.command("tjalist", alias={"TJALIST"})
    async def cmd_tjalist(self, event: AstrMessageEvent):
        """发送 /tjalist 或 /tjalist 2 查看当前群或私聊的历史谱面。"""
        event.stop_event()
        page = extract_command_args(event.message_str, "tjalist") or "1"
        try:
            data = await run_worker(self.history.page, page, scope=chat_scope(event))
            if not data["count"]:
                text = "本会话还没有生成记录。发 /tja 帮助 查看用法。"
            elif not data["items"]:
                text = f"共 {data['pages']} 页，请使用 /tjalist 页码。"
            else:
                first_id = data["items"][0]["id"]
                text = (
                    f"本会话谱面 · 第 {data['page']}/{data['pages']} 页\n"
                    + self._record_lines(data["items"])
                    + f"\n重播用 /tjar #{first_id} 或 /tjar 曲名。"
                    + f"\n取谱用 /tjatja {first_id} 或 /tjatja 曲名，末尾加 -txt 可改为 .txt。"
                )
                if data["page"] < data["pages"]:
                    text += f" 下一页 /tjalist {data['page'] + 1}"
        except InvalidRecordNumber:
            text = USAGE_HINT
        except ChartConfigError:
            text = "请在原会话发送 /tjalist 或 /tjalist 2 查看记录。"
        except Exception:  # noqa: BLE001
            logger.exception("查询 TJA 生成记录失败")
            text = "暂时无法读取生成记录，请稍后重试。"
        yield event.plain_result(text)

    async def _record_key(
        self, query: str, scope: str, command: str, *, option: str = ""
    ) -> str | int:
        if query.startswith(("#", "＃")):
            return query[1:].strip()
        if command == "tjatja":
            if query.isdecimal():
                return query
            if query.startswith("歌名="):
                query = query[3:].strip()
                if not query:
                    raise CommandUsageError("请在 歌名= 后填写完整曲名。")
        matches = await run_worker(self.history.page, scope=scope, name=query)
        if not matches["count"]:
            raise ChartConfigError("本会话没有这个曲名。请用 /tjalist 查找编号。")
        if matches["count"] > 1:
            raise ChartConfigError(
                f"有 {matches['count']} 份同名谱面，请用 /{command} #编号{option} 选择。\n"
                + self._record_lines(matches["items"])
            )
        return matches["items"][0]["id"]

    @filter.command("tjatja", alias={"TJATJA"})
    async def cmd_tjatja(self, event: AstrMessageEvent):
        """用 /tjatja 编号 或 /tjatja 曲名 取谱，末尾可加 -tja（默认）或 -txt。"""
        event.stop_event()
        try:
            query, extension = parse_tja_export(event.message_str)
            scope = chat_scope(event)
            option = " -txt" if extension == "txt" else ""
            key = await self._record_key(query, scope, "tjatja", option=option)
            tja = await run_worker(self.history.tja, key, scope=scope)
            payload = tja.encode("utf-8")
            with TemporaryDirectory(prefix="tja-export-") as folder:
                path = Path(folder) / f"chart-{key}.{extension}"
                await run_worker(path.write_bytes, payload)
                # OneBot may run in another container without access to our files.
                url = ""
                if (
                    getattr(event, "get_platform_name", lambda: "")() == "aiocqhttp"
                    and not _callback_api_configured()
                ):
                    url = "base64://" + b64encode(payload).decode("ascii")
                attachment = Comp.File(name=path.name, file=str(path), url=url)
                await event.send(MessageChain([attachment]))
        except (CommandUsageError, InvalidRecordNumber):
            yield event.plain_result(USAGE_HINT)
        except ChartConfigError as exc:
            yield event.plain_result(str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("发送存档 TJA 文件失败")
            yield event.plain_result("TJA 文件发送失败，请检查文件发送权限后重试。")

    async def _replay_audio(self, event, replay, folder):
        # A new attachment overrides the soundtrack for this playback only.
        if has_audio_or_reply(event):
            try:
                manual = await extract_chat_audio(event, folder)
                if manual:
                    return replace(
                        replay.chart, audio_path=manual.path, audio_name=manual.name
                    )
            except (ChatAudioError, OSError):
                await self._notify(event, "本次引用的音频无法读取，尝试原配乐。")
        chart = replay.chart
        if chart.audio_path or not replay.message_id:
            return chart
        try:
            original = await extract_chat_audio(
                event, folder, original_id=replay.message_id
            )
        except Exception:  # noqa: BLE001 - a stale protocol attachment is nonfatal
            return chart
        if original is None:
            return chart
        if self.config.get("generation", {}).get("archive_chat_audio", True) is True:
            try:
                await run_worker(self.history.recache, replay, original.path)
            except (OSError, RuntimeError, ChartConfigError):
                logger.warning("重新缓存原消息音频失败", exc_info=True)
        return replace(chart, audio_path=original.path, audio_name=original.name)

    async def _replay_chat(self, event, query: str):
        scope = chat_scope(event)
        key = await self._record_key(query, scope, "tjar")
        with TemporaryDirectory(prefix="tja-replay-") as temp:
            folder = Path(temp)
            replay = await run_worker(self.history.restore, key, folder, scope)
            chart = await self._replay_audio(event, replay, folder)
            hint = (
                f"配乐无法读取或已过期，本次发送纯鼓点视频。"
                f"请重新引用音频并发送 /tjar #{replay.id} 恢复配乐。"
            )
            if chart.mode == "audio" and chart.audio_path is None:
                await self._notify(event, hint)
            else:
                await self._notify(
                    event, f"正在重播 #{replay.id}《{chart.title[:48]}》。"
                )
            try:
                payload = await run_worker(
                    render_mp4, chart, replay.bars, for_chat=True
                )
            except subprocess.CalledProcessError:
                if chart.audio_path is None:
                    raise
                await self._notify(event, hint)
                payload = await run_worker(
                    render_mp4,
                    replace(chart, audio_path=None),
                    replay.bars,
                    for_chat=True,
                )
            path = await run_worker(_save_chat_video, self.data_dir, payload)
            await self._send_video(event, path, payload)

    @filter.command("tjar", alias={"TJAR"})
    async def cmd_tjar(self, event: AstrMessageEvent):
        """用 /tjar #编号 或 /tjar 曲名 重播本会话的原谱，支持重新引用音频。"""
        event.stop_event()
        query = extract_command_args(event.message_str, "tjar")
        if not query:
            yield event.plain_result(USAGE_HINT)
            return
        try:
            with self.jobs.slot(Limits.from_config(self.config)):
                await self._replay_chat(event, query)
        except InvalidRecordNumber:
            yield event.plain_result(USAGE_HINT)
        except (ChartConfigError, InferenceBusyError, VideoRenderError) as exc:
            yield event.plain_result(str(exc))
        except Exception:  # noqa: BLE001
            logger.exception("重播 TJA 存档失败")
            yield event.plain_result("重播失败，请检查存档、FFmpeg 和消息发送状态。")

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
            self.records,
            self.record_audio,
            self.render_record,
            self.set_history_limit,
        )
        routes[:] = [entry for entry in routes if entry[1] not in handlers]
