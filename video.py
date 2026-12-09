from __future__ import annotations

import subprocess
from bisect import bisect_right
from math import ceil
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Lock
from typing import TYPE_CHECKING, BinaryIO

from .chart import ChartRequest

if TYPE_CHECKING:
    from PIL import Image, ImageFont

WIDTH = 960
HEIGHT = 540
FPS = 30
LEAD_IN = 1.5
TAIL = 0.5
MAX_VIDEO_BYTES = 4 * 1024 * 1024
AUDIO_FORMATS = {"ogg": "ogg", "wav": "wav", "mp3": "mp3", "flac": "flac", "m4a": "mov"}
ASSETS = Path(__file__).with_name("assets")
PLAY_ART = ASSETS / "ourtaiko-play"
TITLE_FONT = ASSETS / "resource-han-rounded" / "ResourceHanRoundedCN-Heavy.ttf"
DON_COLOR = "#fb795e"
KA_COLOR = "#62d0f5"
NOTE_COLORS = {"1": DON_COLOR, "2": KA_COLOR, "3": DON_COLOR, "4": KA_COLOR}
_render_lock = Lock()


class VideoRenderError(RuntimeError):
    """The chart is available, but its MP4 preview could not be rendered."""


def _resize_panel(panel: Image.Image, width: int, height: int) -> Image.Image:
    from PIL import Image

    # Keep the rounded corners of the upstream nine-slice sprite.
    source_x = (0, 32, panel.width - 32, panel.width)
    source_y = (0, 32, panel.height - 32, panel.height)
    output_x = (0, 25, width - 25, width)
    output_y = (0, 25, height - 25, height)
    output = Image.new("RGBA", (width, height))
    for row in range(3):
        for column in range(3):
            tile = panel.crop(
                (
                    source_x[column],
                    source_y[row],
                    source_x[column + 1],
                    source_y[row + 1],
                )
            )
            size = (
                output_x[column + 1] - output_x[column],
                output_y[row + 1] - output_y[row],
            )
            output.paste(
                tile.resize(size, Image.Resampling.LANCZOS),
                (output_x[column], output_y[row]),
            )
    return output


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


def _write_frames(
    stream: BinaryIO, chart: ChartRequest, bars: list[str], frame_count: int
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    try:
        with Image.open(PLAY_ART / "room_bg.png") as source:
            background = source.convert("RGBA").resize(
                (WIDTH, HEIGHT), Image.Resampling.LANCZOS
            )
        with Image.open(PLAY_ART / "panel.png") as source:
            panel = source.convert("RGBA")
        with Image.open(PLAY_ART / "disc.png") as source:
            disc = source.convert("RGBA")
        title_font = ImageFont.truetype(str(TITLE_FONT), 37)
        label_font = ImageFont.truetype(str(TITLE_FONT), 18)
        number_font = ImageFont.truetype(str(TITLE_FONT), 29)
    except OSError as exc:
        raise VideoRenderError("视频素材缺失或无法读取，请重新安装完整插件。") from exc

    bar_length = 240 / chart.bpm
    notes = [
        (bar_index + slot / len(bar), note)
        for bar_index, bar in enumerate(bars)
        for slot, note in enumerate(bar)
        if note != "0"
    ]
    note_positions = [position for position, _ in notes]
    lane_x, lane_y = 176, 237
    lane_width, lane_height = 720, 136
    hit_x, hit_y = 57, lane_height // 2
    pixels_per_bar = 600
    note_sprites = {}
    for color, small_kind, big_kind in ((DON_COLOR, "1", "3"), (KA_COLOR, "2", "4")):
        note = _tinted_disc(disc, color)
        mark = ImageDraw.Draw(note)
        if color == DON_COLOR:
            mark.ellipse((54, 54, 74, 74), fill="#fff5e8")
        else:
            mark.polygon(((64, 50), (78, 64), (64, 78), (50, 64)), fill="#effaff")
        note_sprites[small_kind] = note.resize((44, 44), Image.Resampling.LANCZOS)
        note_sprites[big_kind] = note.resize((62, 62), Image.Resampling.LANCZOS)
    idle_drum = _tinted_disc(disc, "#a396bc").resize(
        (102, 102), Image.Resampling.LANCZOS
    )
    hit_drums = {
        color: _tinted_disc(disc, color).resize(
            idle_drum.size, Image.Resampling.LANCZOS
        )
        for color in (DON_COLOR, KA_COLOR)
    }

    background.alpha_composite(_resize_panel(panel, 888, 90), (36, 114))
    background.alpha_composite(_resize_panel(panel, 888, 184), (36, 213))
    background.alpha_composite(_resize_panel(panel, 888, 72), (36, 417))
    layout = ImageDraw.Draw(background)
    difficulty = {
        "Easy": "简单",
        "Normal": "普通",
        "Hard": "困难",
        "Oni": "鬼",
        "Edit": "里",
    }[chart.course]
    layout.text(
        (64, 157),
        _fit_title(chart.title, title_font, 616),
        font=title_font,
        fill="#fff4e1",
        anchor="lm",
    )
    layout.text(
        (892, 146), f"{chart.bpm:g} BPM", font=number_font, fill="#ffe09f", anchor="rm"
    )
    layout.text(
        (892, 177),
        f"{difficulty}  Lv.{chart.level}",
        font=label_font,
        fill="#dfd0f5",
        anchor="rm",
    )
    layout.text((895, 450), "击打", font=label_font, fill="#dfd0f5", anchor="rm")
    lane_base = Image.new("RGBA", (lane_width, lane_height), "#170f2b")
    lane_edges = ImageDraw.Draw(lane_base)
    lane_edges.line((0, 1, lane_width, 1), fill="#ea985c", width=2)
    lane_edges.line(
        (0, lane_height - 2, lane_width, lane_height - 2), fill="#a9614f", width=2
    )
    lane_edges.line((hit_x, hit_y, lane_width, hit_y), fill="#312744", width=2)
    progress_width = 475
    segment_width = progress_width / len(bars)

    for frame in range(frame_count):
        chart_position = (frame / FPS - LEAD_IN) / bar_length
        image = background.copy()
        lane = lane_base.copy()
        draw_lane = ImageDraw.Draw(lane)
        for beat in range(4 * len(bars) + 1):
            x = round(hit_x + (beat / 4 - chart_position) * pixels_per_bar)
            if hit_x <= x < lane_width:
                is_bar = beat % 4 == 0
                draw_lane.line(
                    (x, 9, x, lane_height - 9),
                    fill="#9b788e" if is_bar else "#493451",
                    width=2 if is_bar else 1,
                )

        played = bisect_right(note_positions, chart_position)
        drum = idle_drum
        ring = "#f8cf83"
        if played:
            age = (chart_position - note_positions[played - 1]) * bar_length
            pulse = max(0.0, 1.0 - age / 0.17)
            if pulse:
                ring = NOTE_COLORS[notes[played - 1][1]]
                drum = Image.blend(idle_drum, hit_drums[ring], pulse)
                glow_radius = 32 + round(16 * (1 - pulse))
                draw_lane.ellipse(
                    (
                        hit_x - glow_radius,
                        hit_y - glow_radius,
                        hit_x + glow_radius,
                        hit_y + glow_radius,
                    ),
                    outline=ring,
                    width=2,
                )
        draw_lane.ellipse(
            (hit_x - 29, hit_y - 29, hit_x + 29, hit_y + 29), outline=ring, width=4
        )
        visible_end = bisect_right(
            note_positions, chart_position + (lane_width - hit_x + 31) / pixels_per_bar
        )
        for index in range(visible_end - 1, played - 1, -1):
            position, kind = notes[index]
            x = round(hit_x + (position - chart_position) * pixels_per_bar)
            sprite = note_sprites[kind]
            radius = sprite.width // 2
            lane.alpha_composite(sprite, (x - radius, hit_y - radius))
        image.alpha_composite(lane, (lane_x, lane_y))
        image.alpha_composite(drum, (60, lane_y + hit_y - drum.height // 2))

        draw = ImageDraw.Draw(image)
        measure = min(len(bars), max(1, int(chart_position) + 1))
        draw.text(
            (62, 454),
            f"小节 {measure} / {len(bars)}",
            font=label_font,
            fill="#f5e8fa",
            anchor="lm",
        )
        for bar in range(len(bars)):
            left = 173 + round(bar * segment_width)
            right = 173 + round((bar + 1) * segment_width) - 4
            draw.rounded_rectangle((left, 449, right, 459), radius=4, fill="#423458")
            progress = min(1.0, max(0.0, chart_position - bar))
            filled = round(progress * (right - left))
            if filled > 0:
                draw.rounded_rectangle(
                    (left, 449, left + filled, 459), radius=4, fill="#ffc77c"
                )
        for x, color, syllable in ((680, DON_COLOR, "咚"), (739, KA_COLOR, "咔")):
            draw.ellipse((x, 447, x + 13, 460), fill=color)
            draw.text(
                (x + 18, 454), syllable, font=label_font, fill="#f5e8fa", anchor="lm"
            )
        draw.text(
            (845, 450), str(played), font=number_font, fill="#ffe09f", anchor="rm"
        )
        # A compressed frame stream keeps temporary files small with the full stage artwork.
        image.convert("RGB").save(stream, format="JPEG", quality=94, subsampling=0)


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
        "mjpeg",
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
    command += [
        "-metadata",
        (
            "comment=OurTaikoPlay artwork (GPL-3.0). Source: "
            "https://github.com/OurTaiko/OurTaikoPlay/blob/"
            "676f0f76451932cdd5503e340f6b1f7e9138ab13/Documentation/multi-art.swift"
        ),
        "-t",
        f"{duration:.6f}",
        "-movflags",
        "+faststart",
        str(output),
    ]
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
