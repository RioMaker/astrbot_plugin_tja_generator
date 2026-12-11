from __future__ import annotations

import subprocess
import wave
from bisect import bisect_right
from math import ceil, cos, pi, sin
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, BinaryIO

from .chart import BEATS_PER_MEASURE, ChartRequest

if TYPE_CHECKING:
    from PIL import Image, ImageFont

WIDTH = 960
HEIGHT = 540
FPS = 30
LEAD_IN = 1.5
TAIL = 0.5
MAX_VIDEO_BYTES = 24 * 1024 * 1024
MAX_HIT_SOUND_SECONDS = 2.0
CUSTOM_HIT_PEAK = 0.92
AUDIO_FORMATS = {
    "ogg": "ogg",
    "wav": "wav",
    "mp3": "mp3",
    "flac": "flac",
    "m4a": "mov",
    "aac": "aac",
    "amr": "amr",
    "opus": "ogg",
    "webm": "matroska",
}
ASSETS = Path(__file__).with_name("assets")
PLAY_ART = ASSETS / "ourtaiko-play"
HIT_SOUNDS = ASSETS / "hit-sounds"
SAMPLE_RATE = 44100
TITLE_FONT = ASSETS / "resource-han-rounded" / "ResourceHanRoundedCN-Heavy.ttf"
COURSE_ICONS = {
    "Oni": ASSETS / "difficulty" / "oni.png",
    "Edit": ASSETS / "difficulty" / "edit.png",
}
DON_COLOR = "#ec7859"
KA_COLOR = "#68c9d0"
LANE_X = 226
LANE_TOP = 205
LANE_HEIGHT = 121
PIXELS_PER_BAR = 700
_render_lock = Lock()


class VideoRenderError(RuntimeError):
    """The chart is available, but its MP4 preview could not be rendered."""


def _tinted_disc(disc: Image.Image, color: str) -> Image.Image:
    from PIL import Image, ImageChops

    result = ImageChops.multiply(
        disc.convert("RGB"), Image.new("RGB", disc.size, color)
    )
    result.putalpha(disc.getchannel("A"))
    return result


def _fit_title(title: str, font: ImageFont.FreeTypeFont, width: int) -> str:
    text = title[:96]
    if text == title and font.getlength(text) <= width:
        return text
    while font.getlength(f"{text}…") > width:
        text = text[:-1]
    return f"{text}…"


def _note_sprites(disc: Image.Image) -> dict[str, Image.Image]:
    from PIL import Image, ImageDraw

    sprites = {}
    for color, small, big in ((DON_COLOR, "1", "3"), (KA_COLOR, "2", "4")):
        face = _tinted_disc(disc, color)
        note = Image.new("RGBA", disc.size, "#fff8eb")
        note.putalpha(disc.getchannel("A"))
        inset = 6
        face = face.resize(
            (disc.width - 2 * inset, disc.height - 2 * inset), Image.Resampling.LANCZOS
        )
        note.alpha_composite(face, (inset, inset))
        mark = ImageDraw.Draw(note)
        if color == DON_COLOR:
            mark.ellipse((54, 54, 74, 74), fill="#fff4dc")
        else:
            mark.polygon(((64, 50), (78, 64), (64, 78), (50, 64)), fill="#effcff")
        sprites[small] = note.resize((43, 43), Image.Resampling.LANCZOS)
        sprites[big] = note.resize((59, 59), Image.Resampling.LANCZOS)
    return sprites


def _white_layout(
    chart: ChartRequest,
    title_font: ImageFont.FreeTypeFont,
    level_font: ImageFont.FreeTypeFont,
    label_font: ImageFont.FreeTypeFont,
) -> Image.Image:
    from PIL import Image, ImageDraw, ImageOps

    background = Image.new("RGBA", (WIDTH, HEIGHT), "#fdfdfc")
    draw = ImageDraw.Draw(background)
    lane_bottom = LANE_TOP + LANE_HEIGHT
    draw.rectangle((0, LANE_TOP - 4, WIDTH - 1, lane_bottom + 4), fill="#18181b")
    orange = ImageOps.colorize(
        Image.linear_gradient("L").resize((LANE_X - 4, LANE_HEIGHT)),
        "#e65b35",
        "#f0a373",
    )
    background.paste(orange, (0, LANE_TOP))
    for x in range(12, LANE_X - 14, 24):
        draw.polygon(
            (
                (x, LANE_TOP),
                (x + 9, LANE_TOP),
                (x - 39, lane_bottom - 1),
                (x - 48, lane_bottom - 1),
            ),
            fill="#eb8255",
        )
    draw.rounded_rectangle(
        (23, 226, 92, 304), 13, fill="#fff5e5", outline="#703829", width=3
    )

    icon = COURSE_ICONS.get(chart.course)
    if icon:
        with Image.open(icon) as source:
            badge = source.convert("RGBA")
        bounds = (
            badge.getchannel("A")
            .point(lambda alpha: 255 if alpha >= 48 else 0)
            .getbbox()
        )
        if bounds is None:
            raise OSError("Empty difficulty icon")
        badge = badge.crop(bounds)
        badge.thumbnail((56, 60), Image.Resampling.LANCZOS)
        background.alpha_composite(
            badge, (57 - badge.width // 2, 265 - badge.height // 2)
        )
    else:
        label = {"Easy": "简单", "Normal": "普通", "Hard": "困难"}[chart.course]
        draw.text((57, 265), label, font=level_font, fill="#572937", anchor="mm")

    star = []
    for index in range(10):
        angle = index * pi / 5 - pi / 2
        radius = 13 if index % 2 == 0 else 6
        star.append(
            (123 + round(radius * cos(angle)), 249 + round(radius * sin(angle)))
        )
    draw.polygon(star, fill="#ffcd55", outline="#783d30", width=2)
    draw.text(
        (141, 249),
        f"x {chart.level}",
        font=level_font,
        fill="#fff8ee",
        stroke_width=1,
        stroke_fill="#713929",
        anchor="lm",
    )
    draw.text(
        (111, 285), f"{chart.bpm:g} BPM", font=label_font, fill="#582b2a", anchor="lm"
    )
    draw.text(
        (WIDTH // 2, 427),
        _fit_title(chart.title, title_font, WIDTH - 96),
        font=title_font,
        fill="#fffdf6",
        stroke_width=5,
        stroke_fill="#262026",
        anchor="mm",
    )
    return background


def _notes_in_bars(bars: list[str], last_measure_beats: int) -> list[tuple[float, str]]:
    notes = []
    for bar_index, bar in enumerate(bars):
        beats = last_measure_beats if bar_index == len(bars) - 1 else BEATS_PER_MEASURE
        bar_fraction = beats / BEATS_PER_MEASURE
        notes.extend(
            (bar_index + bar_fraction * slot / len(bar), note)
            for slot, note in enumerate(bar)
            if note != "0"
        )
    return notes


def _write_frames(
    stream: BinaryIO, chart: ChartRequest, bars: list[str], frame_count: int
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    try:
        with Image.open(PLAY_ART / "disc.png") as source:
            disc = source.convert("RGBA")
        title_font = ImageFont.truetype(str(TITLE_FONT), 51)
        level_font = ImageFont.truetype(str(TITLE_FONT), 23)
        label_font = ImageFont.truetype(str(TITLE_FONT), 17)
        background = _white_layout(chart, title_font, level_font, label_font)
    except OSError as exc:
        raise VideoRenderError("视频素材缺失或无法读取，请重新安装完整插件。") from exc

    sprites = _note_sprites(disc)
    bar_length = 240 / chart.bpm
    notes = _notes_in_bars(bars, chart.last_measure_beats)
    positions = [position for position, _ in notes]
    bar_lines = [*range(len(bars)), chart.beats / BEATS_PER_MEASURE]
    hit_x, hit_y = 61, LANE_HEIGHT // 2
    lane_width = WIDTH - LANE_X
    lane_base = Image.new("RGBA", (lane_width, LANE_HEIGHT), "#252629")
    lane_edges = ImageDraw.Draw(lane_base)
    lane_edges.rectangle((0, 0, lane_width - 1, 16), fill="#292a2e")
    lane_edges.rectangle(
        (0, LANE_HEIGHT - 15, lane_width - 1, LANE_HEIGHT - 1), fill="#222327"
    )

    for frame in range(frame_count):
        chart_position = (frame / FPS - LEAD_IN) / bar_length
        image = background.copy()
        lane = lane_base.copy()
        draw = ImageDraw.Draw(lane)
        for bar in bar_lines:
            x = round(hit_x + (bar - chart_position) * PIXELS_PER_BAR)
            if hit_x <= x < lane_width:
                draw.line((x, 4, x, LANE_HEIGHT - 5), fill="#797a7c", width=2)
        for radius, color, line_width in ((31, "#4d4e53", 2), (24, "#6b6b70", 3)):
            draw.ellipse(
                (hit_x - radius, hit_y - radius, hit_x + radius, hit_y + radius),
                outline=color,
                width=line_width,
            )

        played = bisect_right(positions, chart_position)
        visible_end = bisect_right(
            positions, chart_position + (lane_width - hit_x + 30) / PIXELS_PER_BAR
        )
        for index in range(visible_end - 1, played - 1, -1):
            position, kind = notes[index]
            x = round(hit_x + (position - chart_position) * PIXELS_PER_BAR)
            sprite = sprites[kind]
            radius = sprite.width // 2
            lane.alpha_composite(sprite, (x - radius, hit_y - radius))
        image.alpha_composite(lane, (LANE_X, LANE_TOP))
        image.convert("RGB").save(stream, format="JPEG", quality=94, subsampling=0)


def _load_hit_sample(
    path: Path,
    *,
    is_custom: bool,
    label: str,
    encoder: str | None = None,
):
    import numpy as np

    max_frames = round(MAX_HIT_SOUND_SECONDS * SAMPLE_RATE)
    try:
        with wave.open(str(path), "rb") as recording:
            if recording.getparams()[:3] == (1, 2, SAMPLE_RATE):
                frames = recording.readframes(
                    min(recording.getnframes(), max_frames)
                    if is_custom
                    else recording.getnframes()
                )
                if not frames:
                    raise ValueError("Empty hit sample")
                audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768
                if is_custom:
                    peak = float(np.abs(audio).max(initial=0.0))
                    if peak <= 1e-6:
                        raise ValueError("Silent custom hit sample")
                    audio = audio * (CUSTOM_HIT_PEAK / peak)
                return audio
            if not is_custom:
                raise ValueError("Invalid hit sample format")
    except (OSError, wave.Error, EOFError, ValueError) as exc:
        if not is_custom:
            raise VideoRenderError(
                "咚咔音效缺失或无法读取，请重新安装完整插件。"
            ) from exc

    ffmpeg = encoder if encoder is not None else which("ffmpeg")
    if ffmpeg is None:
        raise VideoRenderError(f"服务器找不到 FFmpeg，无法解码自定义{label}音效。")
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "-t",
        f"{MAX_HIT_SOUND_SECONDS:.3f}",
        "pipe:1",
    ]
    try:
        decoded = subprocess.run(
            command, capture_output=True, check=True, timeout=15
        ).stdout
    except (subprocess.SubprocessError, OSError) as exc:
        raise VideoRenderError(
            f"无法解码自定义{label}音效，请重新上传有效的音频文件。"
        ) from exc
    usable = len(decoded) - (len(decoded) % 4)
    audio = np.frombuffer(decoded[:usable], dtype="<f4").copy()[:max_frames]
    peak = float(np.abs(audio).max(initial=0.0))
    if not len(audio) or peak <= 1e-6:
        raise VideoRenderError(f"自定义{label}音效为空或静音，请重新上传。")
    return audio * (CUSTOM_HIT_PEAK / peak)


def _write_hit_track(
    output: Path,
    chart: ChartRequest,
    bars: list[str],
    duration: float,
    *,
    encoder: str | None = None,
) -> None:
    import numpy as np

    don_custom = chart.don_sound_path is not None
    ka_custom = chart.ka_sound_path is not None
    samples = {
        "don": _load_hit_sample(
            chart.don_sound_path or (HIT_SOUNDS / "don.wav"),
            is_custom=don_custom,
            label="咚",
            encoder=encoder,
        ),
        "ka": _load_hit_sample(
            chart.ka_sound_path or (HIT_SOUNDS / "ka.wav"),
            is_custom=ka_custom,
            label="咔",
            encoder=encoder,
        ),
    }

    bar_length = 240 / chart.bpm
    track = np.zeros(round(duration * SAMPLE_RATE), dtype=np.float32)
    for position, note in _notes_in_bars(bars, chart.last_measure_beats):
        sound = samples["don" if note in "13" else "ka"]
        start = round((LEAD_IN + position * bar_length) * SAMPLE_RATE)
        if start >= len(track):
            continue
        stop = min(start + len(sound), len(track))
        strength = 0.38 if note in "34" else 0.28
        track[start:stop] += strength * sound[: stop - start]

    # Leave room for the reference music, including when several tails overlap.
    peak = np.abs(track).max(initial=0.0)
    if peak > 0.4:
        track *= 0.4 / peak
    with wave.open(str(output), "wb") as recording:
        recording.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        recording.writeframes(np.rint(track * 32767).astype("<i2").tobytes())


def _encode_command(
    encoder: str,
    hits: Path,
    output: Path,
    chart: ChartRequest,
    duration: float,
) -> list[str]:
    command = [
        encoder,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-c:v",
        "mjpeg",
        "-i",
        "pipe:0",
        "-f",
        "wav",
        "-i",
        str(hits),
    ]
    # OFFSET is when music starts relative to the first bar.
    audio_start = LEAD_IN + chart.offset
    use_audio = chart.audio_path is not None and audio_start < duration
    if use_audio:
        extension = Path(chart.audio_name or chart.audio_path.name).suffix[1:].lower()
        command += ["-protocol_whitelist", "file"]
        if extension in AUDIO_FORMATS:
            command += ["-f", AUDIO_FORMATS[extension]]
        if audio_start < 0:
            command += ["-ss", f"{-audio_start:.6f}"]
        command += ["-i", str(chart.audio_path)]

    command += [
        "-map",
        "0:v:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-maxrate",
        "1200k",
        "-bufsize",
        "2400k",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
    ]
    if use_audio:
        delay = round(max(0, audio_start) * 1000)
        command += [
            "-filter_complex",
            (
                "[1:a:0]pan=stereo|c0=c0|c1=c0[hits];"
                f"[2:a:0]adelay={delay}:all=1[music];"
                "[hits][music]amix=inputs=2:duration=first:weights='1 0.58':"
                "normalize=0[mix]"
            ),
            "-map",
            "[mix]",
        ]
    else:
        command += ["-map", "1:a:0"]
    comment = (
        "OurTaikoPlay artwork (GPL-3.0). Source: "
        "https://github.com/OurTaiko/OurTaikoPlay/blob/"
        "676f0f76451932cdd5503e340f6b1f7e9138ab13/Documentation/multi-art.swift"
    )
    if chart.don_sound_path is None and chart.ka_sound_path is None:
        comment += (
            "\nDrum hits: Versilian Community Sample Library (CC0 1.0)."
            " https://github.com/sgossner/VCSL"
        )
    command += [
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-metadata",
        f"comment={comment}",
        "-t",
        f"{duration:.6f}",
        "-movflags",
        "+faststart",
        str(output),
    ]
    return command


def _encode(
    encoder: str,
    hits: Path,
    output: Path,
    chart: ChartRequest,
    bars: list[str],
    frame_count: int,
    duration: float,
) -> None:
    command = _encode_command(encoder, hits, output, chart, duration)
    timeout = max(40, ceil(duration * 3) + 30)
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stderr is not None
    write_error: BaseException | None = None
    try:
        try:
            _write_frames(process.stdin, chart, bars, frame_count)
        except BrokenPipeError as exc:
            write_error = exc
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
        stderr = process.stderr.read()
        code = process.wait(timeout=timeout)
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        try:
            process.stderr.close()
        except OSError:
            pass
    if code != 0:
        raise subprocess.CalledProcessError(code, command, stderr=stderr)
    if write_error is not None:
        raise write_error


def render_mp4(chart: ChartRequest, bars: list[str]) -> bytes:
    encoder = which("ffmpeg")
    if encoder is None:
        raise VideoRenderError("服务器找不到 FFmpeg。请安装后再生成 MP4。")
    if not _render_lock.acquire(blocking=False):
        raise VideoRenderError("服务器正在生成另一份视频，请稍后重试。")
    try:
        frame_count = ceil((LEAD_IN + chart.beats * 60 / chart.bpm + TAIL) * FPS)
        duration = frame_count / FPS
        with TemporaryDirectory(prefix="tja-preview-") as directory:
            output = Path(directory) / "preview.mp4"
            hits = Path(directory) / "hits.wav"
            _write_hit_track(hits, chart, bars, duration, encoder=encoder)
            _encode(encoder, hits, output, chart, bars, frame_count, duration)
            if not 0 < output.stat().st_size <= MAX_VIDEO_BYTES:
                raise VideoRenderError("MP4 大小超出预览限制。")
            return output.read_bytes()
    except subprocess.TimeoutExpired as exc:
        raise VideoRenderError("MP4 编码超时，请稍后重试。") from exc
    finally:
        _render_lock.release()
