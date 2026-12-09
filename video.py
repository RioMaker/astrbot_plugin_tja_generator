import subprocess
from bisect import bisect_right
from math import ceil
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Lock
from typing import BinaryIO

from .chart import ChartRequest

WIDTH = 960
HEIGHT = 360
FPS = 30
LEAD_IN = 1.5
TAIL = 0.5
MAX_VIDEO_BYTES = 4 * 1024 * 1024
AUDIO_FORMATS = {"ogg": "ogg", "wav": "wav", "mp3": "mp3", "flac": "flac", "m4a": "mov"}
_render_lock = Lock()


class VideoRenderError(RuntimeError):
    """The chart is available, but its MP4 preview could not be rendered."""


def _write_frames(
    stream: BinaryIO, chart: ChartRequest, bars: list[str], frame_count: int
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    bar_length = 240 / chart.bpm
    chart_length = len(bars) * bar_length
    notes = [
        (bar_length * (bar_index + slot / len(bar)), note)
        for bar_index, bar in enumerate(bars)
        for slot, note in enumerate(bar)
        if note != "0"
    ]
    note_times = [time for time, _ in notes]
    beat_length = bar_length / 4
    hit_x, lane_y, lane_right = 164, 174, 917
    pixels_per_second = 340
    don, ka = "#fb6b61", "#64c7f0"
    heading = ImageFont.load_default(size=26)
    label = ImageFont.load_default(size=18)

    background = Image.new("RGB", (WIDTH, HEIGHT), "#12202b")
    layout = ImageDraw.Draw(background)
    layout.text(
        (36, 31),
        f"{chart.course.upper()}   LV {chart.level}",
        font=heading,
        fill="#f6fafb",
    )
    layout.text(
        (924, 35), f"{chart.bpm:g} BPM", font=label, fill="#b7c9d2", anchor="ra"
    )
    layout.rounded_rectangle(
        (36, 96, 924, 252), radius=20, fill="#1b2e3c", outline="#35505e", width=2
    )
    layout.line((hit_x, lane_y, lane_right, lane_y), fill="#385563", width=2)
    for x, color, name in ((44, don, "DON"), (136, ka, "KA")):
        layout.ellipse((x, 308, x + 14, 322), fill=color)
        layout.text((x + 22, 305), name, font=label, fill="#b7c9d2")
    layout.rounded_rectangle((36, 278, 924, 284), radius=3, fill="#324857")

    for frame in range(frame_count):
        chart_time = frame / FPS - LEAD_IN
        image = background.copy()
        draw = ImageDraw.Draw(image)
        for beat in range(4 * len(bars) + 1):
            x = round(hit_x + (beat * beat_length - chart_time) * pixels_per_second)
            if hit_x <= x <= lane_right:
                is_bar = beat % 4 == 0
                draw.line(
                    (x, 117, x, 231),
                    fill="#597583" if is_bar else "#364e5d",
                    width=2 if is_bar else 1,
                )

        played = bisect_right(note_times, chart_time)
        flashing = played > 0 and chart_time - note_times[played - 1] < 0.1
        ring = (don if notes[played - 1][1] in "13" else ka) if flashing else "#b7c9d2"
        draw.ellipse(
            (hit_x - 31, lane_y - 31, hit_x + 31, lane_y + 31), outline=ring, width=4
        )
        for index in range(played, len(notes)):
            time, note = notes[index]
            x = round(hit_x + (time - chart_time) * pixels_per_second)
            radius = 21 if note in "34" else 14
            if x + radius > lane_right:
                break
            draw.ellipse(
                (x - radius, lane_y - radius, x + radius, lane_y + radius),
                fill=don if note in "13" else ka,
                outline="#f6fafb",
                width=2,
            )

        progress = min(1, max(0, chart_time / chart_length))
        if progress > 0:
            draw.rounded_rectangle(
                (36, 278, 36 + round(888 * progress), 284), radius=3, fill="#85ddca"
            )
        measure = min(len(bars), max(1, int(chart_time / bar_length) + 1))
        draw.text(
            (924, 305),
            f"BAR {measure} / {len(bars)}",
            font=label,
            fill="#b7c9d2",
            anchor="ra",
        )
        image.save(stream, format="PNG", compress_level=1)


def _encode(
    encoder: str, frames: BinaryIO, output: Path, chart: ChartRequest, duration: float
) -> None:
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
        "png",
        "-i",
        "pipe:0",
    ]
    # OFFSET is when music starts relative to the first bar.
    audio_start = LEAD_IN + chart.offset
    use_audio = chart.audio_path is not None and audio_start < duration
    if use_audio:
        extension = Path(chart.audio_name).suffix[1:].lower()
        command += ["-protocol_whitelist", "file", "-f", AUDIO_FORMATS[extension]]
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
            "-map",
            "1:a:0",
            "-af",
            f"adelay={delay}:all=1,apad",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
        ]
    command += ["-t", f"{duration:.6f}", "-movflags", "+faststart", str(output)]
    frames.seek(0)
    subprocess.run(command, stdin=frames, capture_output=True, check=True, timeout=40)


def render_mp4(chart: ChartRequest, bars: list[str]) -> bytes:
    encoder = which("ffmpeg")
    if encoder is None:
        raise VideoRenderError("服务器找不到 FFmpeg。请安装后再生成 MP4。")
    if not _render_lock.acquire(blocking=False):
        raise VideoRenderError("服务器正在生成另一份视频，请稍后重试。")
    try:
        frame_count = ceil((LEAD_IN + len(bars) * 240 / chart.bpm + TAIL) * FPS)
        with (
            TemporaryDirectory(prefix="tja-preview-") as directory,
            TemporaryFile() as frames,
        ):
            output = Path(directory) / "preview.mp4"
            _write_frames(frames, chart, bars, frame_count)
            _encode(encoder, frames, output, chart, frame_count / FPS)
            if not 0 < output.stat().st_size <= MAX_VIDEO_BYTES:
                raise VideoRenderError("MP4 大小超出预览限制。")
            return output.read_bytes()
    except subprocess.TimeoutExpired as exc:
        raise VideoRenderError("MP4 编码超时，请稍后重试。") from exc
    finally:
        _render_lock.release()
