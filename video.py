from __future__ import annotations

import re
import subprocess
import wave
from bisect import bisect_left, bisect_right
from functools import lru_cache
from math import ceil, cos, floor, pi, sin
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, BinaryIO

from .chart import (
    BEATS_PER_MEASURE,
    DEFAULT_VIDEO_FPS,
    MAX_SONG_SECONDS,
    SUPPORTED_VIDEO_FPS,
    ChartRequest,
)
from .chart import (
    notes_in_bars as _notes_in_bars,
)
from .specialists import SPECIALISTS
from .tja_import import ImportedChart

if TYPE_CHECKING:
    from PIL import Image, ImageDraw, ImageFont

WIDTH = 960
HEIGHT = 540
FPS = DEFAULT_VIDEO_FPS
LEAD_IN = 1.5
TAIL = 0.5
MAX_VIDEO_BYTES = 32 * 1024 * 1024
MAX_HIT_SOUND_SECONDS = 2.0
CUSTOM_HIT_PEAK = 0.92
REFERENCE_TARGET_RMS = 0.14
MAX_REFERENCE_GAIN = 32.0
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
HUD_SCALE = 4
HUD_FADE_SECONDS = 0.15
_PRESSURE_STYLE = {
    "low": ("低", "#25959b"),
    "mid": ("中", "#dd6842"),
    "high": ("高", "#ce403a"),
}
_FPS_MAXRATE = {
    60: ("2000k", "4000k"),
    90: ("2600k", "5200k"),
    120: ("3200k", "6400k"),
}


def _lead_in(chart: ChartRequest) -> float:
    if isinstance(chart, ImportedChart):
        return max(LEAD_IN, -chart.offset)
    # Named tracks keep their source timeline, including quiet intros and tails.
    return LEAD_IN if chart.song_duration is None else -chart.offset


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


def _note_sprites(disc: Image.Image) -> dict[str, tuple[Image.Image, Image.Image]]:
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
        small_img = note.resize((43, 43), Image.Resampling.LANCZOS)
        big_img = note.resize((59, 59), Image.Resampling.LANCZOS)
        sprites[small] = (small_img.convert("RGB"), small_img.getchannel("A"))
        sprites[big] = (big_img.convert("RGB"), big_img.getchannel("A"))
    return sprites


def _model_watermark(run: str, release: str = "") -> str:
    for model in SPECIALISTS:
        if run == model.run:
            return model.name
    match = re.fullmatch(r"(\d{8}-\d{6})-(.+)", run)
    if not match:
        return run
    version, name = match.groups()
    if release == "audio8-r7-d":
        return f"Audio8 R7-D  ·  {version}"
    if release == name:
        return f"{name.capitalize()}  ·  {version}"
    edition = (
        " " + release.removeprefix("audio8-").replace("-", " ").upper()
        if release
        else ""
    )
    return f"{name.capitalize()}{edition}  ·  {version}"


def _hud_text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    size: int,
    color: str,
    *,
    right_align: bool = False,
) -> None:
    from PIL import ImageFont

    font = ImageFont.truetype(str(TITLE_FONT), size * HUD_SCALE)
    # Align the visible glyphs, including CJK labels and decimal numbers.
    left, top, right, bottom = font.getbbox(text)
    dx = right if right_align else (left + right) / 2
    origin = (round(x * HUD_SCALE - dx), round(y * HUD_SCALE - (top + bottom) / 2))
    draw.text(origin, text, font=font, fill=color)


def _static_white_layout(
    chart: ChartRequest,
    title_font: ImageFont.FreeTypeFont,
    level_font: ImageFont.FreeTypeFont,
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

    if chart.model_run:
        mark_width = 300
        mark = Image.new("RGBA", (mark_width * HUD_SCALE, 40 * HUD_SCALE))
        _hud_text(
            ImageDraw.Draw(mark),
            mark_width - 2,
            20,
            _model_watermark(chart.model_run, chart.model_version),
            14,
            "#a2a4a7",
            right_align=True,
        )
        background.alpha_composite(
            mark.resize((mark_width, 40), Image.Resampling.LANCZOS),
            (WIDTH - mark_width - 22, 9),
        )

    if chart.show_title and chart.title.strip():
        draw.text(
            (WIDTH // 2, 392),
            _fit_title(chart.title.strip(), title_font, WIDTH - 96),
            font=title_font,
            fill="#fffdf6",
            stroke_width=5,
            stroke_fill="#262026",
            anchor="mm",
        )
    return background


def _compose_dynamic_background(
    static_bg: Image.Image,
    *,
    bpm: float,
    constant: float | None,
    pressure: str,
    show_title: bool,
    label_font: ImageFont.FreeTypeFont,
) -> Image.Image:
    from PIL import Image, ImageDraw

    image = static_bg.copy()
    draw = ImageDraw.Draw(image)
    draw.text((111, 285), f"{bpm:g} BPM", font=label_font, fill="#582b2a", anchor="lm")

    scale = HUD_SCALE
    hud = Image.new("RGBA", (520 * scale, 90 * scale))
    draw = ImageDraw.Draw(hud)
    for x in (182, 338):
        draw.rounded_rectangle(
            (x * scale - 2, 24 * scale, x * scale + 2, 66 * scale),
            radius=2,
            fill="#e3e3e3",
        )
    p_label, p_color = _PRESSURE_STYLE.get(pressure, _PRESSURE_STYLE["mid"])
    const_text = f"{constant:g}" if constant is not None else "自动"
    columns = (
        (104, "BPM", f"{bpm:g}", 37, "#28292c"),
        (260, "定数", const_text, 37 if constant is not None else 28, "#28292c"),
        (416, "局部压力", p_label, 30, p_color),
    )
    for x, label, value, size, color in columns:
        _hud_text(draw, x, 23, label, 16, "#77797d")
        _hud_text(draw, x, 60, value, size, color)
    image.alpha_composite(
        hud.resize((520, 90), Image.Resampling.LANCZOS),
        ((WIDTH - 520) // 2, 433 if show_title else 388),
    )

    return image.convert("RGB")


def _hit_circle_sprite() -> tuple[Image.Image, Image.Image]:
    from PIL import Image, ImageDraw

    size = 68
    center = size // 2
    ring = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ring)
    for radius, color, line_width in ((31, "#4d4e53", 2), (24, "#6b6b70", 3)):
        draw.ellipse(
            (center - radius, center - radius, center + radius, center + radius),
            outline=color,
            width=line_width,
        )
    return ring.convert("RGB"), ring.getchannel("A")


def _play_notes(chart, bars):
    if isinstance(chart, ImportedChart):
        return chart.timeline.notes
    return _notes_in_bars(bars, chart.last_measure_beats, chart.meter_units)


def _draw_rolls(draw, rolls, seconds, hit_x, hit_y, width):
    for roll in rolls:
        if roll.end <= seconds:
            continue
        speed = PIXELS_PER_BAR * roll.speed
        x = hit_x + round(max(0, roll.start - seconds) * speed)
        if x > width + 32:
            continue
        tail = hit_x + round((roll.end - seconds) * speed)
        radius = 28 if roll.kind == "6" else 20
        color = "#ff9168" if roll.kind in "79" else "#ffcd55"
        draw.rounded_rectangle(
            (x - radius, hit_y - radius, tail + radius, hit_y + radius),
            radius,
            fill=color,
            outline="#ffffff",
            width=3,
        )
        for dx in (-6, 6):
            draw.ellipse((x + dx - 2, hit_y - 4, x + dx + 2, hit_y + 1), fill="#382419")


def _write_frames(
    stream: BinaryIO,
    chart: ChartRequest,
    bars: list[str],
    frame_count: int,
    *,
    raw: bool = False,
    fps: int | None = None,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    render_fps = fps if fps is not None else chart.video_fps
    try:
        with Image.open(PLAY_ART / "disc.png") as source:
            disc = source.convert("RGBA")
        title_font = ImageFont.truetype(str(TITLE_FONT), 42)
        level_font = ImageFont.truetype(str(TITLE_FONT), 23)
        label_font = ImageFont.truetype(str(TITLE_FONT), 17)
        static_bg = _static_white_layout(chart, title_font, level_font)
    except OSError as exc:
        raise VideoRenderError("视频素材缺失或无法读取，请重新安装完整插件。") from exc

    sprites = _note_sprites(disc)
    hit_ring_rgb, hit_ring_mask = _hit_circle_sprite()
    ring_half = hit_ring_rgb.width // 2

    notes = _play_notes(chart, bars)
    positions = [position for position, _ in notes]
    hit_x, hit_y = 61, LANE_HEIGHT // 2
    lane_width = WIDTH - LANE_X
    if chart.hit_scrolls:
        # In normal #SCROLL mode each note travels at its own BPM times
        # its multiplier. A later note may enter the frame first.
        hit_times = [chart.seconds_at(p) for p in positions]
        velocities = [
            chart.bpm_at(p) * speed * PIXELS_PER_BAR / 240
            for p, speed in zip(positions, chart.hit_scrolls, strict=True)
        ]
        # A single very slow note must not force scanning the whole song per frame.
        arrivals = sorted(
            (when - (lane_width - hit_x + 30) / speed, i)
            for i, (when, speed) in enumerate(zip(hit_times, velocities, strict=True))
        )
        entering = 0
        visible = set()
    bar_lines = chart.bar_lines
    lane_base = Image.new("RGB", (lane_width, LANE_HEIGHT), "#252629")
    lane_edges = ImageDraw.Draw(lane_base)
    lane_edges.rectangle((0, 0, lane_width - 1, 16), fill="#292a2e")
    lane_edges.rectangle(
        (0, LANE_HEIGHT - 15, lane_width - 1, LANE_HEIGHT - 1), fill="#222327"
    )

    steps = BEATS_PER_MEASURE if chart.beat_bpms else 1
    if isinstance(chart, ImportedChart):
        state_times = chart.timeline.times
        states = [(bpm, chart.pressure) for bpm in chart.timeline.rates]
    else:
        measure_count = chart.clock_measures
        bar_pressures = chart.bar_pressures or (chart.pressure,) * measure_count
        count = chart.beats if chart.beat_bpms else measure_count
        state_times = [chart.seconds_at(i / steps) for i in range(count)]
        states = [
            (
                chart.bpm_at(i / steps),
                bar_pressures[min(i // steps, len(bar_pressures) - 1)],
            )
            for i in range(count)
        ]

    @lru_cache(maxsize=4)
    def background(bpm: float, pressure: str) -> Image.Image:
        return _compose_dynamic_background(
            static_bg,
            bpm=bpm,
            constant=chart.difficulty_constant,
            pressure=pressure,
            show_title=chart.show_title,
            label_font=label_font,
        )

    lead_in = _lead_in(chart)
    for frame in range(frame_count):
        seconds = frame / render_fps - lead_in
        chart_position = chart.position_at(seconds)
        index = max(0, bisect_right(state_times, seconds) - 1)
        state = states[index]
        bg_rgb = background(*state)
        elapsed = seconds - state_times[index]
        if index and elapsed < HUD_FADE_SECONDS and state != states[index - 1]:
            previous = background(*states[index - 1])
            image = Image.blend(previous, bg_rgb, elapsed / HUD_FADE_SECONDS)
        else:
            image = bg_rgb.copy()

        lane = lane_base.copy()
        draw = ImageDraw.Draw(lane)
        first_line = bisect_left(bar_lines, chart_position - 1 / PIXELS_PER_BAR)
        last_line = bisect_right(
            bar_lines, chart_position + (lane_width - hit_x) / PIXELS_PER_BAR
        )
        for bar in bar_lines[first_line:last_line]:
            x = round(hit_x + (bar - chart_position) * PIXELS_PER_BAR)
            if hit_x <= x < lane_width:
                draw.line((x, 4, x, LANE_HEIGHT - 5), fill="#797a7c", width=2)
        lane.paste(hit_ring_rgb, (hit_x - ring_half, hit_y - ring_half), hit_ring_mask)
        if isinstance(chart, ImportedChart):
            _draw_rolls(draw, chart.timeline.rolls, seconds, hit_x, hit_y, lane_width)

        played = bisect_right(positions, chart_position)
        if chart.hit_scrolls:
            while entering < len(arrivals) and arrivals[entering][0] <= seconds:
                visible.add(arrivals[entering][1])
                entering += 1
            visible = {i for i in visible if i >= played}
            if len(visible) > 512:
                raise VideoRenderError("同时显示的音符过多，请检查谱面滚动速度。")
            indices = sorted(visible, reverse=True)
        else:
            visible_end = bisect_right(
                positions, chart_position + (lane_width - hit_x + 30) / PIXELS_PER_BAR
            )
            indices = range(visible_end - 1, played - 1, -1)
        for index in indices:
            position, kind = notes[index]
            distance = (
                (hit_times[index] - seconds) * velocities[index]
                if chart.hit_scrolls
                else (position - chart_position) * PIXELS_PER_BAR
            )
            x = round(hit_x + distance)
            sprite_rgb, sprite_mask = sprites[kind]
            radius = sprite_rgb.width // 2
            lane.paste(sprite_rgb, (x - radius, hit_y - radius), sprite_mask)

        image.paste(lane, (LANE_X, LANE_TOP))
        if raw:
            stream.write(image.tobytes())
        else:
            image.save(stream, format="JPEG", quality=94, subsampling=0)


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
) -> float:
    """Write the PCM track and return the gain needed to undo its headroom."""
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

    track = np.zeros(round(duration * SAMPLE_RATE), dtype=np.float32)
    strikes = [(chart.seconds_at(p), note) for p, note in _play_notes(chart, bars)]
    if isinstance(chart, ImportedChart):
        for roll in chart.timeline.rolls:
            strikes.extend(
                (
                    roll.start + (roll.end - roll.start) * i / roll.strikes,
                    "3" if roll.kind == "6" else "1",
                )
                for i in range(roll.strikes)
            )
    for seconds, note in strikes:
        sound = samples["don" if note in "13" else "ka"]
        start = round((_lead_in(chart) + seconds) * SAMPLE_RATE)
        if start >= len(track):
            continue
        stop = min(start + len(sound), len(track))
        strength = 0.38 if note in "34" else 0.28
        track[start:stop] += strength * sound[: stop - start]

    # Keep the existing headroom for practice and reference previews. The
    # named-song mixer can restore it safely before its lookahead limiter.
    restore_gain = max(1.0, float(np.abs(track).max(initial=0.0)) / 0.4)
    if restore_gain > 1:
        track /= restore_gain
    with wave.open(str(output), "wb") as recording:
        recording.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        recording.writeframes(np.rint(track * 32767).astype("<i2").tobytes())
    return restore_gain


def reference_audio_gain(pcm, sample_rate: int) -> float:
    """Measure the chat recording once, without changing the model's mono PCM."""
    import numpy as np

    # Use active 100 ms windows so pauses don't inflate the gain and a single
    # transient doesn't set the level for the entire recording.
    window = max(1, sample_rate // 10)
    starts = np.arange(0, len(pcm), window)
    power = np.add.reduceat(pcm * pcm, starts)
    rms = np.sqrt(power / np.minimum(window, len(pcm) - starts))
    active = rms[rms >= 0.001]  # Ignore windows below -60 dBFS.
    if not active.size:
        return 1.0
    level = float(np.percentile(active, 90))
    return min(MAX_REFERENCE_GAIN, max(1.0, REFERENCE_TARGET_RMS / level))


def _audio_mix_filter(
    chart: ChartRequest, audio_start: float, hit_restore_gain: float
) -> str:
    if chart.song_duration is None:
        delay = round(max(0, audio_start) * 1000)
        music = f"adelay={delay}:all=1"
        if chart.reference_gain > 1:
            # Limit only the boosted recording. Its 0.58 mix weight leaves
            # room for the 0.4 drum peak, even on coincident transients.
            music = (
                f"volume={chart.reference_gain:.6f},"
                f"alimiter=limit=0.9:level=0:latency=1,{music}"
            )
        hit_gain = 1
        limiter = ""
    else:
        # Measure only the selected music, never the hits. Link the channels so
        # a loud passage on one side cannot shift the stereo image.
        music = (
            f"atrim=start={chart.song_start}:duration={chart.song_duration:.6f},"
            "asetpts=PTS-STARTPTS,"
            "acompressor=threshold=0.135:ratio=5:attack=28:release=350:"
            "detection=rms:link=maximum"
        )
        # One roll with overlapping tails must not lower every other hit.
        hit_gain = 1.65 * hit_restore_gain
        # Catch coincident peaks without auto-amplifying or delaying the mix.
        limiter = ",alimiter=limit=0.9:level=0:latency=1"
    return (
        "[1:a:0]pan=stereo|c0=c0|c1=c0[hits];"
        f"[2:a:0]{music}[music];"
        f"[hits][music]amix=inputs=2:duration=first:weights='{hit_gain} 0.58':"
        f"normalize=0{limiter}[mix]"
    )


def _encode_command(
    encoder: str,
    hits: Path,
    output: Path,
    chart: ChartRequest,
    duration: float,
    fps: int,
    *,
    hit_restore_gain: float,
    for_chat: bool = False,
) -> list[str]:
    maxrate, bufsize = _FPS_MAXRATE.get(fps, ("2000k", "4000k"))
    if for_chat and (
        chart.song_duration is not None or isinstance(chart, ImportedChart)
    ):
        # Reserve AAC, container and VBV overhead before encoding a long track.
        budget = floor(MAX_VIDEO_BYTES * 8 * 0.92 / (duration + 2) / 1000) - 128
        rate = min(int(maxrate[:-1]), max(1, budget))
        maxrate, bufsize = f"{rate}k", f"{2 * rate}k"
    command = [
        encoder,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-f",
        "wav",
        "-i",
        str(hits),
    ]
    # OFFSET is when music starts relative to the first bar.
    audio_start = _lead_in(chart) + chart.offset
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
        maxrate,
        "-bufsize",
        bufsize,
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "2",
    ]
    if for_chat:
        # Keep decode and display order identical for inline playback. Bound
        # the distance to a seek point in seconds at every configured FPS.
        command += [
            "-profile:v",
            "baseline",
            "-bf",
            "0",
            "-refs",
            "1",
            "-g",
            str(2 * fps),
            "-sc_threshold",
            "0",
        ]
    if use_audio:
        command += [
            "-filter_complex",
            _audio_mix_filter(chart, audio_start, hit_restore_gain),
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
    command: list[str],
    chart: ChartRequest,
    bars: list[str],
    frame_count: int,
    duration: float,
    fps: int,
) -> None:
    timeout = max(45, ceil(duration * (fps / 15)) + 30)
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
            _write_frames(process.stdin, chart, bars, frame_count, raw=True, fps=fps)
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


def _import_duration(chart: ImportedChart, encoder: str) -> float:
    # Count decoded samples so a bad duration tag cannot clip the intro or outro.
    rate = 8000
    try:
        probe = subprocess.run(
            [
                encoder,
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                AUDIO_FORMATS[chart.audio_path.suffix[1:]],
                "-i",
                str(chart.audio_path),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(rate),
                "-t",
                str(MAX_SONG_SECONDS + 1),
                "-f",
                "u8",
                "pipe:1",
            ],
            capture_output=True,
            timeout=30,
            check=True,
        )
    except subprocess.SubprocessError as exc:
        raise VideoRenderError("无法解码谱包配乐，请检查 OGG/MP3 文件。") from exc
    seconds = len(probe.stdout) / rate
    if not seconds or chart.offset >= chart.duration or -chart.offset >= seconds:
        raise VideoRenderError("配乐为空或与谱面没有重叠，请检查 OFFSET 和配乐。")
    duration = _lead_in(chart) + max(chart.duration + TAIL, chart.offset + seconds)
    if seconds > MAX_SONG_SECONDS or duration > MAX_SONG_SECONDS + LEAD_IN + TAIL:
        raise VideoRenderError("谱包播放时长超过 10 分钟，请分段导入。")
    return duration


def render_mp4(
    chart: ChartRequest, bars: list[str], *, for_chat: bool = False
) -> bytes:
    encoder = which("ffmpeg")
    if encoder is None:
        raise VideoRenderError("服务器找不到 FFmpeg。请安装后再生成 MP4。")
    fps = chart.video_fps if chart.video_fps in SUPPORTED_VIDEO_FPS else FPS
    # Chat and WebUI share admission before decoding. Each renderer has its own
    # temporary directory, frame buffers and FFmpeg process.
    try:
        seconds = (
            _import_duration(chart, encoder)
            if isinstance(chart, ImportedChart)
            else chart.song_duration or (LEAD_IN + chart.duration + TAIL)
        )
        frame_count = ceil(seconds * fps)
        duration = frame_count / fps
        with TemporaryDirectory(prefix="tja-preview-") as directory:
            output = Path(directory) / "preview.mp4"
            hits = Path(directory) / "hits.wav"
            restore_gain = _write_hit_track(
                hits, chart, bars, duration, encoder=encoder
            )
            command = _encode_command(
                encoder,
                hits,
                output,
                chart,
                duration,
                fps,
                hit_restore_gain=restore_gain,
                for_chat=for_chat,
            )
            _encode(command, chart, bars, frame_count, duration, fps)
            if not 0 < output.stat().st_size <= MAX_VIDEO_BYTES:
                raise VideoRenderError("MP4 大小超出预览限制。")
            return output.read_bytes()
    except subprocess.TimeoutExpired as exc:
        raise VideoRenderError("MP4 编码超时，请稍后重试。") from exc
