"""Opt-in end-to-end /tja song evaluation. No bot connection or message sending."""

import argparse
import asyncio
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_feedback import save, snapshot, stamp
from rating_feedback import SHA256, Rating
from score_calibration import rate, summarize, versions
from section_data import PLUGIN, digest


async def replay(dest, queries, targets, rating, folder):
    from test_chat_command import (
        SCHEMA,
        _FakeConfig,
        _FakeContext,
        chat_audio,
        defaults,
    )

    main = import_module(f"{PLUGIN.name}.main")
    plugins = []
    for release in versions():
        config = defaults(SCHEMA)
        config["model"]["seed"] = 17
        plugin = main.TjaGenerator(_FakeContext(), _FakeConfig(config, SCHEMA))
        plugin.model = main.ChartGenerator()
        plugin.model.switch(release.id, plugin.model.audio_release.id)
        plugins.append(plugin)
    results = []
    records = []
    for i, query in enumerate(queries):
        with TemporaryDirectory(dir=folder) as tmp:
            try:
                song = await main.fetch_song(query, Path(tmp), None)
            except chat_audio.ChatAudioError as error:
                records.append({"query": query, "error": str(error)})
                print(query, error)
                continue
            info = {
                "query": query,
                "title": song.title_hint,
                "seconds": song.duration,
                "audio_sha256": digest(song.path),
            }
            records.append(info)
            sample = dest / f"song-{i + 1:02d}"
            sample.mkdir()
            outputs = []
            for target in targets:
                spec = chat_audio.parse_tja_command(
                    f"{query} {target} 鬼", has_audio=False
                )
                if spec.song_query != query or spec.difficulty_constant != target:
                    raise ValueError("Command did not request this song and target")
                for plugin in plugins:
                    chart, opts = plugin._build_chat_request(spec, song)
                    result = plugin.model.generate(chart, opts)
                    filename = f"{result['model_version']}-{target}.tja"
                    (sample / filename).write_bytes(result["tja"].encode())
                    meta = {
                        "group": sample.name,
                        "target": target,
                        "request": "manual",
                        "seed": opts.seed,
                        "course": chart.course,
                        "level": chart.level,
                        "bpm": chart.bpm,
                        "offset": chart.offset,
                        "beats": chart.beats,
                        "file": filename,
                    }
                    outputs.append((meta, result, chart))
            batch = rate(rating, outputs)
            save(sample / "ratings.json", {"source": info, "rows": batch})
            results.extend(batch)
            print(song.title_hint, len(batch))
    save(dest / "sources.json", records)
    if not results:
        raise ValueError("No complete recording was available")
    report = {
        "split": "song_requests",
        "clock": "automatic",
        "grid": "automatic",
        "seed": 17,
        "targets": targets,
        "judges": SHA256,
        "songs": len({r["group"] for r in results}),
        "versions": summarize(results),
    }
    save(dest / "requests.json", report)
    print(dest)
    for name, v in report["versions"].items():
        print(
            name,
            v["peak"]["manual"],
            v["clip_grade"]["manual"],
            v["v2"]["manual"],
            v["v3"]["manual"],
        )


def main(args):
    sys.path[:0] = [str(PLUGIN), str(PLUGIN / "tests")]
    from test_chat_command import _install_astrbot_stubs, _restore_astrbot_stubs

    dest = args.output / "eval" / (stamp() + "-requests")
    dest.mkdir(parents=True)
    snapshot(
        dest / "source",
        [
            "tools/score_requests.py",
            "tools/fit_peak.py",
            "peak.py",
            "tools/score_calibration.py",
            "tools/rating_feedback.py",
            "main.py",
            "audio_analysis.py",
            "tempo.py",
            "audio8.py",
            "releases.py",
            "calibration.py",
            "song_source.py",
            "_conf_schema.json",
        ],
    )
    with TemporaryDirectory() as tmp:
        saved = _install_astrbot_stubs(Path(tmp))
        try:
            asyncio.run(
                replay(dest, args.songs, args.targets, Rating(args.rating), tmp)
            )
        finally:
            _restore_astrbot_stubs(saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rating", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("songs", nargs="+")
    parser.add_argument(
        "--targets",
        nargs="+",
        type=float,
        default=[5.5, 6.5, 7.5, 8.5, 9.5, 10, 10.5, 11.1],
    )
    main(parser.parse_args())
