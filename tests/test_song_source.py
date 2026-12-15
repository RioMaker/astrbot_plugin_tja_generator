import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from test_first8 import ROOT

source = import_module(f"{ROOT.name}.song_source")
clip = import_module(f"{ROOT.name}.song_clip")
rate = source.ANALYSIS_SAMPLE_RATE


def track(song_id, title="夏祭り", artist="歌手", duration=180):
    return {
        "id": song_id,
        "name": title,
        "ar": [{"name": artist}],
        "dt": duration * 1000,
    }


class ClipTests(unittest.TestCase):
    def test_rank_titles_artist_and_translations_without_losing_instrumentals(self):
        rows = [
            track(1, "夏祭り Remix"),
            track(2, artist="A"),
            dict(track(3), transNames=["夏日祭典"]),
            track(4, "夏祭り 纯音乐"),
        ]
        for query, expected in (
            ("夏祭り", 2),
            ("夏祭り 歌手", 3),
            ("歌手 夏祭り", 3),
            ("夏日祭典", 3),
            ("夏祭り 纯音乐", 4),
        ):
            with self.subTest(query=query):
                self.assertEqual(source.ranked(query, rows)[0].id, expected)
        self.assertFalse(source.ranked("x", [None, {}, track("abc")]))
        self.assertEqual(len(source.ranked("夏祭り", rows + [rows[0]])), 4)
        self.assertEqual([s.id for s in source.ranked("夏祭り 歌手", rows)], [3])

    def test_lyrics_exclude_credits_intros_and_multiple_timestamps_work(self):
        text = "[00:59]作曲：作者\n[01:00]间奏\n[01:03]...\n[01:36.50][01:39]开唱\n"
        self.assertEqual(clip.lyric_times(text), [96.5, 99])
        text += "".join(f"[01:{s}]歌词\n" for s in range(42, 60, 3))
        pcm = np.ones(180 * rate, np.float32)
        self.assertEqual(clip.clip_start(pcm, 30, text), 95)
        self.assertEqual(clip.clip_start(pcm, 30, "[01:00]a\n[01:03]b\n[01:06]c"), 60)

    def test_energy_picks_audible_section_and_fits_short_track(self):
        pcm = np.zeros(160 * rate, np.float32)
        pcm[100 * rate : 130 * rate] = 0.5
        self.assertEqual(clip.clip_start(pcm, 30, ""), 100)
        self.assertEqual(clip.clip_start(pcm[: 20 * rate], 30, ""), 0)
        self.assertEqual(clip.clip_start(np.ones(70 * rate, np.float32), 30, ""), 40)


class SourceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pcm = np.linspace(-1, 1, 180 * rate, dtype=np.float32)
        self.songs = [track(1)]
        self.rows = {1: {"id": 1, "url": "https://m1.music.126.net/a", "time": 180000}}
        self.lookups = []
        self.lyrics = ""

        async def api(session, endpoint, **args):
            self.lookups.append((endpoint, args))
            if endpoint == "search/get":
                return {"result": {"songs": self.songs}}
            if endpoint == "song/lyric":
                if self.lyrics is None:
                    raise ValueError
                return {"lrc": {"lyric": self.lyrics}}
            return {"data": [self.rows[int(args["ids"][1:-1])]]}

        for attr, kwargs in (
            ("_json", {"side_effect": api}),
            ("_download", {"return_value": self.root / "music.mp3"}),
            ("decode_mono_pcm", {"return_value": (self.pcm, False)}),
        ):
            mock = patch.object(source, attr, **kwargs)
            setattr(self, attr, mock.start())
            self.addCleanup(mock.stop)

    async def test_skip_unavailable_trial_mismatched_id_and_fetch_same_recording(self):
        self.songs = [track(i) for i in range(1, 5)]
        self.rows[1].update(url=None, code=-110)
        self.rows[2] = {
            "id": 2,
            "url": "trial",
            "freeTrialInfo": {"start": 0, "end": 30},
        }
        self.rows[3] = {"id": 999, "url": "wrong"}
        self.rows[4] = {"id": 4, "url": "ok", "time": 180000}
        self.lyrics = "".join(f"[00:{s}]歌词\n" for s in range(20, 49, 3))
        song = await source.fetch_song("夏祭り", self.root, 30)
        self.assertFalse(song.full)
        self.assertEqual(song.duration, 30)
        self.assertEqual(self._download.call_args.args[1], "ok")
        self.assertEqual(self.lookups[-1][1]["id"], 4)
        self.assertNotEqual(song.start, 60)
        self.assertEqual(song.pcm[0], self.pcm[rate * song.start])
        self.assertEqual(song.pcm[-1], self.pcm[rate * (song.start + 30) - 1])
        song = await source.fetch_song("夏祭り", self.root, None)
        self.assertTrue(song.full)
        self.assertEqual((song.start, song.duration), (0, 180))
        self.assertNotEqual(self.lookups[-1][0], "song/lyric")

    async def test_unavailable_lyrics_do_not_prevent_a_clip(self):
        self.lyrics = None
        song = await source.fetch_song("夏祭り", self.root, 12)
        self.assertEqual(song.duration, 12)

    async def test_only_trials_are_reported_and_can_never_count_as_full(self):
        self.rows[1]["freeTrialInfo"] = {"start": 40, "end": 60}
        self.decode_mono_pcm.return_value = (self.pcm[: 20 * rate], False)
        with self.assertRaisesRegex(source.ChatAudioError, "试听"):
            await source.fetch_song("夏祭り", self.root, None)
        self._download.assert_not_called()
        song = await source.fetch_song("夏祭り", self.root, 30)
        self.assertEqual((song.preview, song.full, song.duration), (True, False, 20))

    async def test_partial_missing_or_oversized_tracks_are_not_full_songs(self):
        for pcm, truncated in ((self.pcm[: 30 * rate], False), (self.pcm, True)):
            self.decode_mono_pcm.return_value = (pcm, truncated)
            with self.assertRaises(source.ChatAudioError):
                await source.fetch_song("夏祭り", self.root, None)
        self.songs = [track(1, duration=800)]
        with self.assertRaisesRegex(source.ChatAudioError, "超过"):
            await source.fetch_song("夏祭り", self.root, None)
        self.songs = []
        with self.assertRaisesRegex(source.ChatAudioError, "没有搜到"):
            await source.fetch_song("无结果", self.root, None)


class DownloadTests(unittest.IsolatedAsyncioTestCase):
    async def test_reject_redirect_off_cdn_wrong_length_overflow_and_invalid_format(
        self,
    ):
        session = MagicMock()
        response = session.get.return_value.__aenter__.return_value
        response.content_length = None
        response.status = 302
        response.headers = {"Location": "https://example.org/bad"}
        url = "http://m1.music.126.net/audio"
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaises(ValueError):
                await source._download(session, url, directory, None)
            session.get.assert_called_once_with(
                "https://m1.music.126.net/audio", allow_redirects=False
            )
            response.status = 200

            async def chunks(size):
                yield b"ID3"
                yield b"audio"

            response.content.iter_chunked = MagicMock(side_effect=chunks)
            with patch.object(source, "MAX_BYTES", 7), self.assertRaises(ValueError):
                await source._download(session, url, directory, None)
            with self.assertRaises(ValueError):
                await source._download(session, url, directory, 9)
            path = await source._download(session, url, directory, 8)
            self.assertEqual(path.read_bytes(), b"ID3audio")

            async def bad(size):
                yield b"<html>"

            response.content.iter_chunked.side_effect = bad
            with self.assertRaises(ValueError):
                await source._download(session, url, directory, None)
