"""Select the generator from the request, with one inference slot per plugin."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .audio8 import AudioEightModel
from .chart import ChartConfigError, ChartRequest, audio_difficulty_constant
from .first8 import FirstEightModel, GenerationOptions
from .r7_pack import PACK
from .releases import LEGACY, RELEASES, STABLE, score_report
from .sections import summary
from .specialists import SPECIALISTS, Mayoi, specialist_catalog, specialist_for


class InferenceBusyError(RuntimeError):
    """Another request is already using this model instance."""


class ChartGenerator:
    def __init__(self, data_dir: Path | None = None):
        self._lock = Lock()
        self._parameters = FirstEightModel()
        self._specialists = {item.name: item() for item in SPECIALISTS}
        self._data_dir = data_dir
        self._file = None if data_dir is None else data_dir / "audio8-selection.json"
        self._audio, self._warning, self._pinned = self._restore()
        try:
            self._audio.check_optional_files()
        except (OSError, ValueError):
            self._audio = AudioEightModel(LEGACY)
            self._warning = "模型文件缺失或损坏，暂用 R1。请检查安装包后重新选择版本。"
            self._pinned = False
        self._audio_cache: dict[str, AudioEightModel] = {
            self._audio.release.id: self._audio
        }

    def _restore(self):
        if self._file is not None:
            try:
                saved = json.loads(self._file.read_text("utf-8"))
                release = RELEASES[saved["version"]]
                if release.test_only:
                    raise ValueError("测试版不能设为全局默认")
                if saved["hashes"] != release.describe()["hashes"]:
                    raise ValueError("版本文件已变更")
                return AudioEightModel(release, self._data_dir), "", True
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError):
                return (
                    AudioEightModel(LEGACY),
                    "已保存的版本记录失效，暂用 R1。请重新选择版本。",
                    False,
                )
        return AudioEightModel(STABLE), "", False

    def _save(self, release):
        if self._file is None:
            return
        self._file.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": release.id, "hashes": release.describe()["hashes"]}
        path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self._file.parent, delete=False
            ) as tmp:
                path = Path(tmp.name)
                json.dump(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(path, self._file)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    @property
    def audio_release(self):
        """Snapshot before audio analysis. Check the same ID under the inference lock."""
        return self._audio.release

    def catalog(self):
        return {
            "active": self._audio.release.id,
            "default": STABLE.id,
            "warning": self._warning,
            "pinned": self._pinned,
            "versions": [
                r.describe()
                for r in RELEASES.values()
                if not r.frontend
                or r == self.audio_release
                or (self._data_dir is not None and (self._data_dir / PACK).is_file())
            ],
            "specialists": specialist_catalog(),
            "benchmark": score_report(),
            "test_benchmark": score_report(test=True),
        }

    def resolve_audio_release(self, version: str | None = None):
        if version is None:
            return self._audio.release
        if not isinstance(version, str) or version not in RELEASES:
            raise ChartConfigError("请选择列表中的 Audio8 版本。")
        return RELEASES[version]

    def _get_audio_model(self, version: str) -> AudioEightModel:
        if version == self._audio.release.id:
            return self._audio
        cached = self._audio_cache.get(version)
        if cached is not None:
            return cached
        candidate = AudioEightModel(RELEASES[version], self._data_dir)
        candidate.check_optional_files()
        self._audio_cache[version] = candidate
        return candidate

    def switch(self, version: str, expected: str):
        if (
            not isinstance(version, str)
            or version not in RELEASES
            or not isinstance(expected, str)
            or expected not in RELEASES
        ):
            raise ChartConfigError("请选择列表中的 Audio8 版本。")
        if RELEASES[version].test_only:
            tag = version.removeprefix("audio8-").upper()
            raise ChartConfigError(
                f"{tag} 仅供测试，不能设为全局默认。请在命令中用 模型={tag} 指定，或在生成页单次选择。"
            )
        if not self._lock.acquire(blocking=False):
            raise InferenceBusyError("模型正在使用中，请稍后再切换。")
        try:
            if self._audio.release.id != expected:
                raise InferenceBusyError("当前版本已变更，请刷新后重新确认。")
            candidate = AudioEightModel(RELEASES[version], self._data_dir)
            candidate.verify()
            self._save(candidate.release)
            self._audio, self._warning, self._pinned = (
                candidate,
                "",
                self._file is not None,
            )
            self._audio_cache[version] = candidate
            return self.catalog()
        finally:
            self._lock.release()

    def generate(
        self,
        chart: ChartRequest,
        options: GenerationOptions,
        *,
        on_start: Callable[[], None] | None = None,
    ) -> dict:
        if not self._lock.acquire(blocking=False):
            raise InferenceBusyError("正在生成另一份谱面，请稍后再试。")
        try:
            model: FirstEightModel | AudioEightModel = self._parameters
            specialist = None
            if options.specialist is not None:
                specialist = self._specialists[specialist_for(options.specialist).name]
            if chart.mode == "audio" and not isinstance(specialist, Mayoi):
                if options.audio_version is not None:
                    model = self._get_audio_model(options.audio_version)
                else:
                    if (
                        options.expected_version is not None
                        and options.expected_version != self._audio.release.id
                    ):
                        raise InferenceBusyError(
                            "Audio8 版本已变更，请刷新模型版本后再生成。"
                        )
                    model = self._audio
                if options.require_audio_controls and not (
                    model.release.palette or model.release.joint
                ):
                    raise ChartConfigError(
                        "当前 Audio8 R1 不支持指定配色，请去掉风格和温度后重试。"
                    )
            if on_start is not None:
                on_start()
            if isinstance(specialist, Mayoi):
                return specialist.generate(chart, options)
            result = model.generate(chart, options)
            if specialist is None:
                return result
            updated = specialist.apply(
                chart,
                result,
                audio_difficulty_constant(options.source_constant, chart.level),
            )
            if result.get("sections") and result["hits"] != updated["hits"]:
                cuts = [0, *(segment["last"] for segment in result["sections"])]
                updated["sections"] = summary(cuts, chart, updated["bars"])
                if (
                    updated.get("calibration")
                    and isinstance(model, AudioEightModel)
                    and model.release.policy
                ):
                    updated["calibration"] = result["calibration"].copy()
                    model.measure_peak(chart, updated)
            return updated
        finally:
            self._lock.release()
