# coding=utf-8

import bisect
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile

from shutil import which

import pysubs2

from radarr.history import history_log_movie
from sonarr.history import history_log
from subtitles.processing import ProcessSubtitlesResult
from languages.get_languages import language_from_alpha2
from utilities.binaries import get_binary, BinaryNotFound
from utilities.path_mappings import path_mappings
from app.config import settings
from app.jobs_queue import jobs_queue
from subtitles.tools.subsyncer import SubSyncer

# alass aligns two subtitles files in seconds; anything close to this is stuck
ALASS_TIMEOUT = 600
# ffmpeg can turn these into srt; bitmap subtitles (PGS, VobSub) can't be a reference
TEXT_CODECS = {'subrip', 'ass', 'ssa', 'mov_text', 'webvtt', 'text'}
# A line counts as aligned when it starts this close to a line of the reference
HIT_TOLERANCE_MS = 300
# Share of aligned lines below which the result is rejected. Subtitles of another episode or release that alass
# forced onto the reference land around 25-35% by chance; correctly aligned ones above 40%, mostly above 80%.
MIN_HIT_RATE = 0.4


class AlassUnavailable(Exception):
    pass


def check_alass(path):
    # for the settings test button, RuntimeError says what went wrong
    exe = _alass_exe(path)
    if not exe:
        raise RuntimeError(f'alass executable not found ({path or "alass-cli is not in PATH"})')
    try:
        return subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f'Could not run {exe} --version: {e}')


def _alass_exe(path):
    # the release binary is called alass-cli, some packages install it as alass
    return which(path) if path else (which('alass-cli') or which('alass'))


def hit_rate(reference_path, synced_path):
    """Share of the synced subtitles lines that start within HIT_TOLERANCE_MS of a reference line."""
    ref = sorted(e.start for e in pysubs2.load(reference_path, encoding='utf-8-sig') if e.plaintext.strip())
    starts = [e.start for e in pysubs2.load(synced_path, encoding='utf-8-sig') if e.plaintext.strip()]
    if not ref or not starts:
        return 0.0

    def distance(t):
        i = bisect.bisect(ref, t)
        return min(abs(t - ref[j]) for j in (i - 1, i) if 0 <= j < len(ref))

    return sum(distance(t) <= HIT_TOLERANCE_MS for t in starts) / len(starts)


class AlassSyncer(SubSyncer):
    """Synchronize against a subtitles track with alass, which also fixes subtitles that are off by a different
    amount in different parts of the video (cuts, ads, another release) and framerate differences.

    alass is only used with a subtitles reference: an external file, the chosen embedded track or, by default, every
    embedded text track, keeping the result that lines up best. For audio references and videos without a text
    track, ffsubsync is used instead.
    """

    def sync(self, video_path, srt_path, srt_lang, hi, forced, reference=None, sonarr_series_id=None,
             sonarr_episode_id=None, radarr_id=None, job_id=None, force_sync=False, **kwargs):
        try:
            exe = _alass_exe(settings.subsync.alass_path.strip())
            if not exe:
                raise AlassUnavailable(f'executable not found: {settings.subsync.alass_path.strip() or "alass-cli"}')
            with tempfile.TemporaryDirectory(prefix='bazarr-alass-') as tmp:
                # Tracks in other languages split and merge sentences differently, so the one this translation
                # follows (often English, but not always) lines up best; try each and keep the best result.
                hits, synced = -1.0, None
                for i, ref in enumerate(self._references(video_path, reference, force_sync, tmp)):
                    out = os.path.join(tmp, f'synced{i}{os.path.splitext(srt_path)[1]}')
                    self._run(exe, ref, srt_path, out)
                    rate = hit_rate(ref, out)
                    logging.debug(f'BAZARR alass against {ref}: {rate:.0%} of the lines line up')
                    if rate > hits:
                        hits, synced = rate, out

                if hits < MIN_HIT_RATE:
                    why = (f'only {hits:.0%} of the lines line up with the reference, these subtitles are probably '
                           f'for another release or episode')
                    logging.warning(f'BAZARR alass left these subtitles untouched ({why}): {srt_path}')
                    jobs_queue.update_job_progress(job_id=job_id, progress_message=f'Subtitles left untouched ({why})')
                    return
                # copied into the existing file, so it keeps its owner and permissions
                shutil.copyfile(synced, srt_path)
            self.sync_result = {'sync_was_successful': True}
            message = (f"{language_from_alpha2(srt_lang)} subtitles synchronized with alass, {hits:.0%} of the lines "
                       f"line up with the reference.")
            self._log_history(message, video_path, srt_path, srt_lang, hi, forced, sonarr_series_id,
                              sonarr_episode_id, radarr_id)
        except AlassUnavailable as e:
            logging.info(f'BAZARR alass is not used ({e}), using ffsubsync instead')
            return super().sync(video_path=video_path, srt_path=srt_path, srt_lang=srt_lang, hi=hi, forced=forced,
                                reference=reference, sonarr_series_id=sonarr_series_id,
                                sonarr_episode_id=sonarr_episode_id, radarr_id=radarr_id, job_id=job_id,
                                force_sync=force_sync, **kwargs)
        except subprocess.TimeoutExpired:
            logging.error(f'BAZARR alass did not finish within {ALASS_TIMEOUT} seconds, original subtitles left '
                          f'untouched: {srt_path}')
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, BinaryNotFound) as e:
            logging.error(f'BAZARR alass failed for this subtitle file: {srt_path}. {e}')

    def _references(self, video_path, reference, force_sync, tmp):
        """Paths of the subtitles files to align against, or AlassUnavailable when there is none to use."""
        if reference and reference != video_path and os.path.isfile(reference):
            return [reference]
        if reference and reference.startswith('a:'):
            raise AlassUnavailable('an audio track was chosen as the reference')
        if reference and reference.startswith('s:') and reference[2:].isdigit():
            streams = [f'0:{reference}']
        elif settings.subsync.force_audio and not force_sync:
            raise AlassUnavailable('the audio track is forced as the reference in settings')
        else:
            streams = self._text_streams(video_path)
            if not streams:
                raise AlassUnavailable('the video has no text subtitles track to use as the reference')

        # one pass over the video for all the tracks
        paths = [os.path.join(tmp, f'reference{i}.srt') for i in range(len(streams))]
        command = [get_binary('ffmpeg'), '-nostdin', '-v', 'error', '-y', '-i', video_path]
        for stream, path in zip(streams, paths):
            command += ['-map', stream, '-f', 'srt', path]
        logging.debug(f'BAZARR extracting the alass references: {command}')
        result = subprocess.run(command, capture_output=True, text=True, timeout=ALASS_TIMEOUT, **_popen_kwargs())
        extracted = [path for path in paths if os.path.isfile(path) and os.path.getsize(path)]
        if not extracted:
            raise AlassUnavailable(f'could not extract subtitles track {", ".join(streams)}: '
                                   f'{result.stderr.strip()[-300:]}')
        return extracted

    @staticmethod
    def _text_streams(video_path):
        """ffmpeg map specifiers of the embedded text subtitles tracks; forced ones hold too few lines to align on."""
        command = [get_binary('ffprobe'), '-v', 'error', '-select_streams', 's', '-show_streams', '-of', 'json',
                   video_path]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True, **_popen_kwargs())
        # ponytail: every track is tried, one alass run of a second or two each; pick by language if a video with
        # dozens of tracks ever makes that slow
        return [f'0:{s["index"]}' for s in json.loads(result.stdout).get('streams', [])
                if s.get('codec_name') in TEXT_CODECS and not s.get('disposition', {}).get('forced', 0)]

    @staticmethod
    def _run(exe, reference, srt_path, synced):
        command = [exe, reference, srt_path, synced]
        logging.debug(f'BAZARR running alass: {command}')
        result = subprocess.run(command, capture_output=True, text=True, timeout=ALASS_TIMEOUT, **_popen_kwargs())
        if result.returncode != 0 or not os.path.isfile(synced):
            raise RuntimeError(f'Exit code {result.returncode}. {result.stderr.strip()[-500:]}')

    @staticmethod
    def _log_history(message, video_path, srt_path, srt_lang, hi, forced, sonarr_series_id, sonarr_episode_id,
                     radarr_id):
        if sonarr_series_id:
            prr = path_mappings.path_replace_reverse
        else:
            prr = path_mappings.path_replace_reverse_movie

        result = ProcessSubtitlesResult(message=message,
                                        reversed_path=prr(video_path),
                                        downloaded_language_code2=srt_lang,
                                        downloaded_provider=None,
                                        score=None,
                                        forced=forced,
                                        subtitle_id=None,
                                        reversed_subtitles_path=prr(srt_path),
                                        hearing_impaired=hi)

        if sonarr_episode_id:
            history_log(action=5, sonarr_series_id=sonarr_series_id, sonarr_episode_id=sonarr_episode_id,
                        result=result)
        else:
            history_log_movie(action=5, radarr_id=radarr_id, result=result)


def _popen_kwargs():
    # no console window popping up for every sync on Windows
    if sys.platform == 'win32':
        return {'creationflags': subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {}
