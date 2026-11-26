import json
import os
import stat
import sys
import textwrap

import pytest

from subtitles import sync as sync_module
from subtitles.tools import alass as alass_module
from subtitles.tools.alass import AlassSyncer, check_alass, hit_rate


def _srt(*starts):
    """An srt file body with a two second line starting at each of the given seconds."""
    def ts(seconds):
        ms = round(seconds * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    return "\n".join(f"{i}\n{ts(s)} --> {ts(s + 2)}\nline {i}\n" for i, s in enumerate(starts, 1))


REFERENCE = _srt(*range(10, 100, 5))
# the subtitles as alass would put them: every line on a reference line
ALIGNED = REFERENCE
# subtitles of another episode squeezed onto the reference: hardly any line on a reference line
MISALIGNED = _srt(*(t + 2.5 for t in range(10, 100, 5)))


def _script(tmp_path, name, body):
    exe = tmp_path / name
    exe.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


def _fake_alass(tmp_path, output=ALIGNED, returncode=0):
    # records its arguments and writes `output` to the output path, like alass-cli REF IN OUT
    return _script(tmp_path, "alass-cli", f"""
        import json, sys
        args = sys.argv[1:]
        if args == ['--version']:
            print('alass-cli 2.0.0')
            sys.exit(0)
        open({str(tmp_path / 'alass.json')!r}, 'w').write(json.dumps(args))
        if {returncode} == 0:
            open(args[2], 'w').write({output!r})
        sys.exit({returncode})
    """)


@pytest.fixture
def subtitle(tmp_path):
    srt = tmp_path / "movie.en.srt"
    srt.write_text(_srt(*range(11, 101, 5)))
    return srt


@pytest.fixture
def reference(tmp_path):
    srt = tmp_path / "movie.de.srt"
    srt.write_text(REFERENCE)
    return srt


@pytest.fixture
def history(monkeypatch):
    calls = []
    monkeypatch.setattr(alass_module, "history_log_movie", lambda **kwargs: calls.append(kwargs))
    return calls


@pytest.fixture
def ffsubsync(monkeypatch):
    calls = []
    monkeypatch.setattr(alass_module.SubSyncer, "sync", lambda self, **kwargs: calls.append(kwargs))
    return calls


@pytest.fixture
def media(tmp_path, monkeypatch):
    """Fake ffprobe and ffmpeg: a video with a forced, an SDH and a plain text subtitles track, and a PGS one."""
    streams = [{"index": 2, "codec_name": "hdmv_pgs_subtitle", "disposition": {}},
               {"index": 3, "codec_name": "subrip", "disposition": {"forced": 1}},
               {"index": 4, "codec_name": "subrip", "disposition": {}, "tags": {"title": "English SDH"}},
               {"index": 5, "codec_name": "subrip", "disposition": {}}]
    ffprobe = _script(tmp_path, "ffprobe", f"""
        import json
        print(json.dumps({{"streams": {streams!r}}}))
    """)
    # track 4 has the timing the subtitles follow, track 5 splits its lines elsewhere
    tracks = {"0:4": REFERENCE, "0:5": MISALIGNED, "0:s:1": REFERENCE}
    ffmpeg = _script(tmp_path, "ffmpeg", f"""
        import json, sys
        args = sys.argv[1:]
        open({str(tmp_path / 'ffmpeg.json')!r}, 'w').write(json.dumps(args))
        for i, arg in enumerate(args):
            if arg == '-map':
                open(args[i + 4], 'w').write({tracks!r}[args[i + 1]])
    """)
    monkeypatch.setattr(alass_module, "get_binary", {"ffprobe": ffprobe, "ffmpeg": ffmpeg}.get)
    return tmp_path


def _sync(subtitle, **kwargs):
    syncer = AlassSyncer()
    syncer.sync(video_path="/movies/movie.mkv", srt_path=str(subtitle), srt_lang="en", hi=False, forced=False,
                radarr_id=1, **kwargs)
    return syncer


def test_aligned_result_replaces_subtitles_in_place_and_logs_history(tmp_path, monkeypatch, subtitle, reference,
                                                                      history):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path))
    inode = os.stat(subtitle).st_ino

    syncer = _sync(subtitle, reference=str(reference))

    assert syncer.sync_result == {"sync_was_successful": True}
    assert subtitle.read_text() == ALIGNED
    # written into the existing file, which keeps its owner and permissions
    assert os.stat(subtitle).st_ino == inode
    args = json.loads((tmp_path / "alass.json").read_text())
    assert args[:2] == [str(reference), str(subtitle)]
    assert "100% of the lines" in history[0]["result"].message


def test_misaligned_result_leaves_subtitles_untouched(tmp_path, monkeypatch, subtitle, reference, history):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path, output=MISALIGNED))
    original = subtitle.read_text()

    syncer = _sync(subtitle, reference=str(reference))

    assert syncer.sync_result is None
    assert subtitle.read_text() == original
    assert history == []


def test_failed_run_leaves_subtitles_untouched(tmp_path, monkeypatch, subtitle, reference, history):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path, returncode=1))
    original = subtitle.read_text()

    syncer = _sync(subtitle, reference=str(reference))

    assert syncer.sync_result is None
    assert subtitle.read_text() == original


def test_every_text_track_is_tried_and_the_best_result_kept(tmp_path, monkeypatch, subtitle, media, history):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path))
    monkeypatch.setattr(alass_module.settings.subsync, "force_audio", False)

    syncer = _sync(subtitle)

    assert syncer.sync_result == {"sync_was_successful": True}
    ffmpeg = json.loads((tmp_path / "ffmpeg.json").read_text())
    # all text tracks in one pass, but not the bitmap and not the forced one
    assert [ffmpeg[i + 1] for i, arg in enumerate(ffmpeg) if arg == "-map"] == ["0:4", "0:5"]
    # the result against track 4, which comes first, beats the one against track 5
    assert subtitle.read_text() == ALIGNED
    assert "100% of the lines" in history[0]["result"].message


def test_chosen_embedded_track_is_the_reference(tmp_path, monkeypatch, subtitle, media, history):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path))

    _sync(subtitle, reference="s:1")

    ffmpeg = json.loads((tmp_path / "ffmpeg.json").read_text())
    assert ffmpeg[ffmpeg.index("-map") + 1] == "0:s:1"


@pytest.mark.parametrize("reference, force_audio, force_sync", [
    ("a:0", False, False),  # an audio track was chosen
    (None, True, False),  # audio is forced for automatic syncs
])
def test_audio_references_fall_back_to_ffsubsync(tmp_path, monkeypatch, subtitle, ffsubsync, reference, force_audio,
                                                 force_sync):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path))
    monkeypatch.setattr(alass_module.settings.subsync, "force_audio", force_audio)

    _sync(subtitle, reference=reference, force_sync=force_sync)

    assert len(ffsubsync) == 1
    assert ffsubsync[0]["reference"] == reference
    assert not (tmp_path / "alass.json").exists()


def test_video_without_text_track_falls_back_to_ffsubsync(tmp_path, monkeypatch, subtitle, ffsubsync):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", _fake_alass(tmp_path))
    monkeypatch.setattr(alass_module.settings.subsync, "force_audio", False)
    ffprobe = _script(tmp_path, "ffprobe", """
        import json
        print(json.dumps({"streams": [{"index": 2, "codec_name": "hdmv_pgs_subtitle"}]}))
    """)
    monkeypatch.setattr(alass_module, "get_binary", {"ffprobe": ffprobe}.get)

    _sync(subtitle)

    assert len(ffsubsync) == 1


def test_missing_executable_falls_back_to_ffsubsync(tmp_path, monkeypatch, subtitle, reference, ffsubsync):
    monkeypatch.setattr(alass_module.settings.subsync, "alass_path", str(tmp_path / "missing"))

    _sync(subtitle, reference=str(reference))

    assert len(ffsubsync) == 1


def test_check_alass(tmp_path):
    assert check_alass(_fake_alass(tmp_path)) == "alass-cli 2.0.0"
    with pytest.raises(RuntimeError, match="not found"):
        check_alass(str(tmp_path / "missing"))


def test_hit_rate(tmp_path, reference):
    synced = tmp_path / "synced.srt"
    synced.write_text(_srt(10.2, 15, 21, 32.5))
    # 10.2 and 15 start on a reference line, 21 and 32.5 don't
    assert hit_rate(str(reference), str(synced)) == 0.5


def test_engine_setting_selects_alass(monkeypatch):
    monkeypatch.setattr(sync_module.settings.subsync, "engine", "alass")
    assert isinstance(sync_module._create_subsyncer(), AlassSyncer)
