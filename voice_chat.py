"""Microphone side of the Live Coach: "hey erg AI" detection that works while the coach talks.

One audio stream plays the coach's voice and records the mic, so we know exactly what the
speakers are playing and can subtract it from what the mic hears. The result goes to Vosk,
an offline speech recognizer, which waits for the wake phrase and then for the end of the
question. Nothing is sent anywhere from here; only the recorded question leaves, when the
caller transcribes it.
"""

import json
import os
import queue
import re
import tempfile
import threading
import zipfile
from collections import deque

import numpy as np
import requests
import sounddevice as sd
import vosk

SAMPLE_RATE = 24000   # Google's Chirp3-HD rate; Vosk resamples internally
BLOCK = 384           # samples per echo-canceller step (16 ms)
VOSK_MODEL = "vosk-model-small-en-us-0.15"  # ~40 MB, downloaded on first use
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL}.zip"
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Vosk may only answer with these phrases. The ones after the first line are decoys that
# soak up similar-sounding speech; without them "hey Eric" counts as the wake phrase.
WAKE_GRAMMAR = ["hey erg a i", "hey erg ai", "hey erg eye",
                "hey", "hey eric", "hey there", "hey siri", "hey are", "hey i", "the erg", "early", "her",
                "urge", "energy", "argue", "are you", "hurry", "[unk]"]
WAKE_RE = re.compile(r"\bhey( \w+)? erg (ai|a|i|eye)\b")
# Vosk tends to hear these in background noise and in the tail of the wake phrase
FILLER = {"the", "a", "i", "ai", "eye", "huh", "uh", "um", "hey"}

PREROLL_S = 2.0       # audio kept from before detection, so a question said in one breath isn't clipped
PAUSE_S = 0.4         # report a pause after this long, so transcription can get a head start
END_SILENCE_S = 0.9   # question is over after this long without new words
NO_SPEECH_S = 5.0     # give up if nothing follows the wake phrase
MAX_QUESTION_S = 15.0


def load_speech_model():
    # Vosk's own downloader fails certificate checks on python.org builds of Python; requests doesn't
    path = os.path.join(MODEL_DIR, VOSK_MODEL)
    if not os.path.isdir(path):
        print("Downloading the speech model (40 MB, first run only)...")
        os.makedirs(MODEL_DIR, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
            archive = os.path.join(tmp, "model.zip")
            with requests.get(VOSK_MODEL_URL, stream=True, timeout=30) as response, open(archive, "wb") as f:
                response.raise_for_status()
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
            os.rename(os.path.join(tmp, VOSK_MODEL), path)  # only appears once complete
    vosk.SetLogLevel(-1)
    return vosk.Model(path)


class EchoCanceller:
    """Removes the coach's own voice from the mic signal.

    Partitioned-block frequency-domain Kalman filter: it learns how speaker output reaches the
    mic (up to parts * BLOCK samples of room echo) and keeps working while the athlete talks
    over the coach.
    """
    FORGET = 0.998  # lower adapts faster; 0.9995 missed twice as many wake phrases in tests

    def __init__(self, parts=10):
        shape = (parts, BLOCK + 1)
        self.far_spectra = np.zeros(shape, complex)
        self.weights = np.zeros(shape, complex)
        self.uncertainty = np.ones(shape)
        self.noise = np.full(BLOCK + 1, 1e-3)
        self.last_far = np.zeros(BLOCK)

    def process(self, mic, far):
        """mic, far: BLOCK float samples in [-1, 1]. Returns mic without the echo of far."""
        self.far_spectra = np.roll(self.far_spectra, 1, axis=0)
        self.far_spectra[0] = np.fft.rfft(np.concatenate([self.last_far, far]))
        self.last_far = far
        echo = np.fft.irfft((self.far_spectra * self.weights).sum(axis=0))[BLOCK:]
        clean = mic - echo

        error = np.fft.rfft(np.concatenate([np.zeros(BLOCK), clean]))
        self.noise = 0.8 * self.noise + 0.2 * np.abs(error) ** 2
        power = np.abs(self.far_spectra) ** 2
        gain = self.uncertainty * self.far_spectra.conj() / (
            0.5 * (power * self.uncertainty).sum(axis=0) + self.noise + 1e-6)
        step = np.fft.irfft(gain * error, axis=1)
        step[:, BLOCK:] = 0  # keep each partition's impulse response causal
        self.weights += np.fft.rfft(step, axis=1)
        keep = self.FORGET ** 2
        self.uncertainty = (keep * (1 - 0.5 * (gain * self.far_spectra).real) * self.uncertainty
                            + (1 - keep) * (np.abs(self.weights) ** 2 + 1e-7))
        return clean


class AudioIO:
    """Speaker output, plus the mic when mic=True, in one stream.

    interrupt() silences playback at once and returns a new epoch. play() ignores audio tagged
    with an older epoch, so speech that was already on its way can't restart after it.
    """
    LATENCY = 0.1  # seconds buffered by the sound card: long enough to ride out busy frames

    def __init__(self, mic=False):
        self.epoch = 0
        self.captured = queue.Queue()  # (mic bytes, speaker bytes, seconds the echo lags by)
        self._buffer = bytearray()
        self._lock = threading.Lock()
        options = dict(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK, latency=self.LATENCY)
        if mic:
            self._stream = sd.RawStream(callback=self._duplex, **options)
        else:
            self._stream = sd.RawOutputStream(callback=self._output, **options)
        self._stream.start()

    def _fill(self, out):
        with self._lock:
            chunk = bytes(self._buffer[:len(out)])
            del self._buffer[:len(out)]
        chunk += bytes(len(out) - len(chunk))
        out[:] = chunk
        return chunk

    def _output(self, out, frames, time_info, status):
        self._fill(out)

    def _duplex(self, mic, out, frames, time_info, status):
        lag = time_info.outputBufferDacTime - time_info.inputBufferAdcTime
        if lag <= 0:  # some audio drivers don't report times
            lag = sum(self._stream.latency)
        self.captured.put((bytes(mic), self._fill(out), lag))

    def play(self, pcm, epoch):
        with self._lock:
            if epoch == self.epoch:
                self._buffer += pcm

    def interrupt(self):
        with self._lock:
            self._buffer.clear()
            self.epoch += 1
            return self.epoch

    @property
    def playing(self):
        return bool(self._buffer)

    def close(self):
        self._stream.stop()
        self._stream.close()


class Listener(threading.Thread):
    """Waits for the wake phrase, then records the question that follows.

    The callbacks run on this thread:
    on_wake()                 as soon as the phrase is recognised
    on_pause(pcm, draft)      when the athlete pauses and may be done
    on_question(pcm, draft)   when the question ends. pcm is 16-bit mono at SAMPLE_RATE and may
                              start with the wake phrase; draft is Vosk's rough transcript.
                              pcm is None if nothing was asked. If draft is the same as in the
                              last on_pause, nothing was said since.
    """

    def __init__(self, audio, on_wake, on_pause, on_question):
        super().__init__(daemon=True)
        model = load_speech_model()
        self._wake = vosk.KaldiRecognizer(model, SAMPLE_RATE, json.dumps(WAKE_GRAMMAR))
        self._dictation = vosk.KaldiRecognizer(model, SAMPLE_RATE)
        self.audio = audio
        self.on_wake, self.on_pause, self.on_question = on_wake, on_pause, on_question
        self._canceller = EchoCanceller()
        self._far = None  # delay line that lines speaker audio up with its echo
        self._preroll = deque(maxlen=int(PREROLL_S * SAMPLE_RATE / BLOCK))
        self._pending = []
        self._question = None  # list of clean blocks while recording, else None
        self._finished = ""    # words Vosk has settled on
        self._heard = ""       # those plus its current guess
        self._last_word_s = 0.0
        self._paused = False
        self._silent_blocks = 0

    def run(self):
        while True:
            self.process(*self.audio.captured.get())

    def process(self, mic, far, lag):
        mic = np.frombuffer(mic, np.int16)
        self._check_permission(mic)
        if self._far is None:
            # Start 10 ms early; the canceller covers the next 160 ms, so lag needn't be exact
            self._far = np.zeros(int(min(max(lag - 0.01, 0), 1) * SAMPLE_RATE))
        self._far = np.concatenate([self._far, np.frombuffer(far, np.int16) / 32768])
        aligned, self._far = self._far[:BLOCK], self._far[BLOCK:]

        clean = self._canceller.process(mic / 32768, aligned)
        block = (np.clip(clean, -1, 1) * 32767).astype(np.int16).tobytes()
        self._preroll.append(block)
        if self._question is not None:
            self._question.append(block)
        self._pending.append(block)
        if len(self._pending) == 4:  # 64 ms at a time is plenty for Vosk
            pcm, self._pending = b"".join(self._pending), []
            if self._question is None:
                self._detect_wake(pcm)
            else:
                self._follow_question(pcm)

    def _check_permission(self, mic):
        # macOS delivers pure zeros instead of an error when mic access is denied
        self._silent_blocks = -1 if self._silent_blocks < 0 or mic.any() else self._silent_blocks + 1
        if self._silent_blocks == int(5 * SAMPLE_RATE / BLOCK):
            print("[chat] The microphone is silent. On macOS, allow microphone access for your terminal/VS Code.")

    @staticmethod
    def _feed(recognizer, pcm):
        """(text, is_final) after hearing pcm."""
        if recognizer.AcceptWaveform(pcm):
            return json.loads(recognizer.Result())["text"], True
        return json.loads(recognizer.PartialResult())["partial"], False

    def _detect_wake(self, pcm):
        if WAKE_RE.search(self._feed(self._wake, pcm)[0]):
            self.on_wake()
            self._wake.Reset()
            self._question = list(self._preroll)
            self._question_start = len(self._question)
            self._finished = self._heard = ""
            self._last_word_s = 0.0
            self._paused = False

    def _follow_question(self, pcm):
        text, final = self._feed(self._dictation, pcm)
        heard = f"{self._finished} {text}".strip()
        if final:
            self._finished = heard
        elapsed = (len(self._question) - self._question_start) * BLOCK / SAMPLE_RATE
        if heard != self._heard:
            self._heard, self._last_word_s, self._paused = heard, elapsed, False
        asked = bool(set(heard.split()) - FILLER)
        if asked and elapsed - self._last_word_s >= END_SILENCE_S or elapsed >= MAX_QUESTION_S:
            self._finish(asked)
        elif not asked and elapsed >= NO_SPEECH_S:
            self._finish(False)
        elif asked and not self._paused and elapsed - self._last_word_s >= PAUSE_S:
            self._paused = True
            self.on_pause(b"".join(self._question), heard)

    def _finish(self, asked):
        pcm, self._question = b"".join(self._question), None
        self._dictation.Reset()
        self.on_question(pcm if asked else None, self._heard)
