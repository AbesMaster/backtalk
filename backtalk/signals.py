# backtalk: talk to your Claude Code agent out loud.
# Copyright (C) 2026 Jared Rhodenizer
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The signal bus — tiny files any other program can watch.

The voice line leaves notes; faces read the notes. That one dumb trick
is the whole integration surface:

  .voice_state        idle | listening | thinking | speaking
  .voice_waveform     JSON {ts, samples: [64 floats]} while audio plays
  .voice_loading_pid  exists while the thinking sound is playing
  .voice_rate_limits  JSON {window: {utilization, resets_at}} — only
                      written when show_usage is on

Written to signals_dir (default: the repo root). Visualizers built on
this contract just work.

THE BAREHANDS SEAM: set barehands_state_dir in backtalk.json to a
barehands checkout's state/ folder and the same signals are mirrored in
its format (state/state as a bare word, state/wave.json normalized
0..1) — the on-screen ring becomes your agent's face with zero glue.

Every write is wrapped: the bus must never crash the voice line.
"""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

from backtalk.config import CFG

_DIR = CFG["signals_dir"]
_STATE_FILE = os.path.join(_DIR, ".voice_state")
_WAVEFORM_FILE = os.path.join(_DIR, ".voice_waveform")
_LOADING_PID_FILE = os.path.join(_DIR, ".voice_loading_pid")
_DIRECTION_FILE = os.path.join(_DIR, ".voice_direction")
_REPLY_DONE_FILE = os.path.join(_DIR, ".voice_reply_done")
_RATE_LIMIT_FILE = os.path.join(_DIR, ".voice_rate_limits")
_BRAIN_FILE = os.path.join(_DIR, ".voice_brain")
# The face writes this to ask for a brain flip; main.py consumes it.
BRAIN_REQUEST_FILE = os.path.join(_DIR, ".brain_request")
# Same, for the model picker (sonnet/opus/fable/haiku).
MODEL_REQUEST_FILE = os.path.join(_DIR, ".model_request")


def set_brain(key: str, label: str):
    """Which brain is talking ("claude" | "deepseek"), for the face's pill."""
    try:
        with open(_BRAIN_FILE, "w") as f:
            f.write(json.dumps({"key": key, "label": label,
                                "ts": time.time()}))
    except OSError:
        pass

_BH = CFG.get("barehands_state_dir") or ""
_BH_STATE = os.path.join(_BH, "state") if _BH else ""
_BH_WAVE = os.path.join(_BH, "wave.json") if _BH else ""

_THINKING_SOUND = CFG.get("thinking_sound") or ""

_WAVEFORM_MIN_INTERVAL = 1.0 / 15   # ~15 writes/sec is plenty for 60fps reads
_last_waveform_write = 0.0
_VOL = 0.35                 # matches the old afplay -v 0.35
_static_halt = threading.Event()
_static_thread: threading.Thread | None = None


def set_state(name: str):
    """Write the state. Never raises — the show must go on."""
    try:
        with open(_STATE_FILE, "w") as f:
            f.write(name)
    except OSError:
        pass
    if _BH_STATE:
        try:
            with open(_BH_STATE, "w") as f:
                f.write(name)
        except OSError:
            pass


def feed_waveform(pcm: np.ndarray):
    """Feed one PCM block (int16) — throttled, downsampled to 64 points.

    Also re-asserts state="speaking" on the same throttle: this only runs
    while the mouth is audibly playing, so the bus self-heals within
    ~70ms if a stray writer stomps the state mid-speech. (That self-heal
    rule once closed a bug that took a whole evening to find.)"""
    global _last_waveform_write
    if pcm.size == 0:
        return
    now = time.time()
    if now - _last_waveform_write < _WAVEFORM_MIN_INTERVAL:
        return
    _last_waveform_write = now
    try:
        idx = np.linspace(0, pcm.size - 1, 64).astype(int)
        raw = pcm[idx].astype(float)
        with open(_WAVEFORM_FILE, "w") as f:
            f.write(json.dumps({"ts": now, "samples": raw.tolist()}))
        if _BH_WAVE:
            norm = np.clip(np.abs(raw) / 32768.0, 0.0, 1.0)
            with open(_BH_WAVE, "w") as f:
                f.write(json.dumps({"ts": now, "samples": norm.tolist()}))
    except (OSError, ValueError):
        pass
    set_state("speaking")


def direction(items):
    """Stage directions the agent wrote into its reply, published at the
    moment the audio carrying them starts playing.

    Your agent can emit `<<anything>>` inline and backtalk will never speak
    it. What the tag MEANS is deliberately not backtalk's business: it
    publishes the raw strings and something else decides. That is the whole
    reason this is a file and not a plugin API.

    The timing is the point, and it is the one part a watcher cannot do for
    itself: these fire when the sentence becomes AUDIBLE, not when the model
    generated it. A screen cue lands on the spoken word instead of seconds
    early. Never raises."""
    if not items:
        return
    try:
        with open(_DIRECTION_FILE, "w") as f:
            f.write(json.dumps({"ts": time.time(), "directions": list(items)}))
    except OSError:
        pass


def reply_done():
    """One reply has finished speaking and its audio has fully drained.

    Distinct from the state going idle, which also happens in the gaps
    BETWEEN sentences of the same reply. Anything waiting for the agent to
    genuinely stop talking wants this rather than a state flicker. Never
    raises."""
    try:
        with open(_REPLY_DONE_FILE, "w") as f:
            f.write(json.dumps({"ts": time.time()}))
    except OSError:
        pass


_rate_limits: dict = {}


def set_rate_limit(window: str, utilization, resets_at):
    """One usage window's reading — how much of the plan is spent.

    Merged rather than replaced, because the reading arrives one window
    at a time and a face wants to draw both at once. `utilization` is a
    0..1 fraction (or None when the window has not reported a number
    yet, which is a real state and not an error); `resets_at` is a unix
    epoch.

    NOTHING CALLS THIS UNLESS show_usage IS ON. That is a privacy
    default, not a performance one: this is the account holder's own
    spend, and it renders on a face that may well be pointed at a
    camera. It never appears without being asked for. (Community fix,
    ai-visualizer issue #1.)

    Never raises."""
    if not window:
        return
    _rate_limits[window] = {"utilization": utilization,
                            "resets_at": resets_at}
    try:
        with open(_RATE_LIMIT_FILE, "w") as f:
            f.write(json.dumps(_rate_limits))
    except OSError:
        pass


def _player_cmd(path: str) -> list[str] | None:
    if sys.platform == "darwin":
        return ["afplay", "-v", "0.35", path]
    for cand in ("ffplay", "aplay", "paplay"):
        from shutil import which
        if which(cand):
            if cand == "ffplay":
                return ["ffplay", "-nodisp", "-autoexit", "-loglevel",
                        "quiet", "-volume", "35", path]
            return [cand, path]
    return None


def _static_afplay(path, halt):
    """Fallback player: the original afplay, restarted until told to stop."""
    cmd = _player_cmd(path)
    if not cmd:
        return
    while not halt.is_set():
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
        except OSError:
            return
        while p.poll() is None and not halt.is_set():
            time.sleep(0.1)
        if p.poll() is None:
            try:
                p.terminate()
            except OSError:
                pass
            return


def _static_stream(path, halt):
    """Loop the clip, on the SAME speaker the voice comes out of.

    Two bugs met here. The clip is 36 seconds and used to play exactly
    once, so any think longer than that finished in silence - and the
    visualiser deliberately stays quiet while .voice_loading_pid exists,
    so nothing else filled the gap either. And afplay follows the SYSTEM
    DEFAULT device while mouth pins the voice by NAME, because PortAudio
    renumbers its device list whenever the iPhone joins or leaves. The
    two can therefore land on different outputs: the reply is audible and
    the thinking sound plays into nothing.

    Resolving through _speaker_index keeps them together, and re-resolving
    on every pass means a device that moves mid-think is picked up on the
    next loop instead of going silent until the next restart.
    """
    import wave
    try:
        import sounddevice as sd
        from backtalk.mouth import _speaker_index
    except Exception:
        return _static_afplay(path, halt)
    while not halt.is_set():
        try:
            with wave.open(path, "rb") as w:
                fr, ch = w.getframerate(), w.getnchannels()
                with sd.OutputStream(samplerate=fr, channels=ch,
                                     dtype="float32",
                                     device=_speaker_index()) as out:
                    while not halt.is_set():
                        raw = w.readframes(2048)
                        if not raw:
                            break          # clip ended - loop round again
                        a = (np.frombuffer(raw, dtype=np.int16)
                             .astype(np.float32) / 32768.0 * _VOL)
                        out.write(a.reshape(-1, ch))
        except Exception:
            # A device that vanished mid-stream, or no PortAudio at all.
            return _static_afplay(path, halt)


def static_start():
    """Optional thinking sound - loops while the brain works."""
    global _static_thread
    if not _THINKING_SOUND or not os.path.exists(_THINKING_SOUND):
        return
    static_stop()
    _static_halt.clear()
    t = threading.Thread(target=_static_stream,
                         args=(_THINKING_SOUND, _static_halt), daemon=True)
    _static_thread = t
    t.start()
    try:
        with open(_LOADING_PID_FILE, "w") as f:
            f.write(str(os.getpid()))
    except OSError:
        pass


def static_stop():
    global _static_thread
    _static_halt.set()
    t, _static_thread = _static_thread, None
    if t is not None and t.is_alive():
        # Chunks are ~46ms, so this returns almost immediately. It is a
        # join rather than fire-and-forget because the very next thing the
        # caller does is open its own stream on the same device.
        t.join(timeout=0.5)
    try:
        os.remove(_LOADING_PID_FILE)
    except OSError:
        pass
