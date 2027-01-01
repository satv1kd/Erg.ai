"""Erg.ai Live Coach: real-time, voice-coached erg technique feedback.

Reads the camera with OpenCV, tracks strokes with main.py's detector logic
(via toolbox.StrokeDetector), averages knee/body angle curves over a sliding
window of the last few strokes, gets coaching cues from OpenAI
(toolbox.gpt_wrapper) and speaks them with Google Cloud TTS.
Say "hey erg AI" at any time, even while it's talking, to ask a question (voice_chat.py).

    python Bluetooth_test.py                      # webcam 0, spoken coaching
    python Bluetooth_test.py --style "Default"    # use a saved style, skip the add-a-style prompt
    python Bluetooth_test.py --video test_dir/satvik_erg.mp4 --headless --no-voice --offline
    python Bluetooth_test.py --say "Quick TTS test"
"""

import argparse
import asyncio
import io
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import textwrap
import threading
import time
import wave
from collections import deque

import cv2
from google.cloud import texttospeech
from openai import AsyncOpenAI

import main as prototype  # pose helpers from the original prototype
import pose_compat
import stroke_styles
import toolbox  # also loads .env (OPENAI_API_KEY)

try:
    import voice_chat  # streamed playback and spoken questions; needs sounddevice and vosk
except (ImportError, OSError):  # OSError: PortAudio library missing
    voice_chat = None


VOICE = "en-US-Chirp3-HD-Kore"  # ~0.6s per cue vs ~3.2s for Gemini-TTS Kore, but no style prompt
LANGUAGE = "en-US"
SAMPLE_RATE = 24000             # Chirp3-HD native rate; streamed as 16-bit mono PCM

FRAME_WIDTH = 1280        # frames are resized to this width (keeps overlay text sizes sane)
EMA_ALPHA = 0.275         # main.py's smoothing value
VERT_SCALE = 1.2          # main.py's ghost body line length
LOST_POSE_RESET_S = 1.5   # rower out of frame this long -> re-pick side, drop partial stroke

TRANSCRIBE_MODEL = "gpt-4o-mini-transcribe"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# ------------------Voice------------------

def _voice():
    return texttospeech.VoiceSelectionParams(language_code=LANGUAGE, name=VOICE)


async def stream_speech(client, texts, audio, epoch) -> None:
    """Speaks an async iterator of sentences, playing each PCM chunk as it arrives.

    Sentences go out as soon as they're written, so a reply starts playing while the LLM is
    still generating the rest. Returns when everything has been heard.
    """
    config = texttospeech.StreamingSynthesizeConfig(
        voice=_voice(),
        streaming_audio_config=texttospeech.StreamingAudioConfig(
            audio_encoding=texttospeech.AudioEncoding.PCM,
            sample_rate_hertz=SAMPLE_RATE,
        ),
    )

    async def requests():
        yield texttospeech.StreamingSynthesizeRequest(streaming_config=config)
        async for text in texts:
            yield texttospeech.StreamingSynthesizeRequest(input=texttospeech.StreamingSynthesisInput(text=text))

    carry = b""  # int16 samples are 2 bytes; hold an odd trailing byte for the next chunk
    responses = await client.streaming_synthesize(requests())
    try:
        async for response in responses:
            data = carry + response.audio_content
            cut = len(data) - len(data) % 2
            carry = data[cut:]
            audio.play(data[:cut], epoch)
    finally:
        responses.cancel()  # no-op if finished; stops paying for audio nobody will hear if interrupted
    while audio.playing and audio.epoch == epoch:
        await asyncio.sleep(0.02)
    await asyncio.sleep(audio.LATENCY)  # what the sound card has already buffered


def synthesize(text: str, out_path: str = "output.wav") -> str:
    # LINEAR16 is a WAV, which afplay/aplay/winsound can all play without extra deps
    response = texttospeech.TextToSpeechClient().synthesize_speech(
        input=texttospeech.SynthesisInput(text=text),
        voice=_voice(),
        audio_config=texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        ),
    )

    with open(out_path, "wb") as f:
        f.write(response.audio_content)
    return out_path


def play_audio(path: str) -> bool:
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["afplay", path], check=False)
    elif system == "Linux" and shutil.which("aplay"):
        subprocess.run(["aplay", "-q", path], check=False)
    elif system == "Windows":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)
    else:
        return False
    return True


def speak_file(text: str) -> bool:
    # No sounddevice: fetch the whole WAV, then play it with the OS player
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        synthesize(text, path)
        return play_audio(path)
    finally:
        os.remove(path)


# ------------------Coach------------------

class Coach:
    """Gives cues and answers spoken questions, one at a time, on a background asyncio loop.

    OpenCV needs the main thread, so the loop has its own. Whatever the coach is doing is one
    task; hearing "hey erg AI" silences the speakers and cancels it, then starts a chat task.
    """

    def __init__(self, use_llm=True, voice=True, style=None, listen=False):
        self.style = style  # stroke_styles row the cues aim for (None = default)
        self.last_timing = None  # averaged catch/finish markers of the last analysed window
        self.use_llm = use_llm
        self.voice = voice
        self.status = "idle"
        self.last_feedback = None
        self.cues_given = 0
        self.questions_asked = 0
        self._strokes = []   # most recent strokes, for answering questions
        self._history = deque(maxlen=12)  # chat messages; 6 questions and answers
        self._task = None
        self._question = None  # future for the question being asked
        self._early = None     # (draft, transcription task) started at the last pause
        self._warmup = None
        self._tts = None
        self._openai = None
        self.audio = None
        self.listening = False
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        if listen:
            self._start_listening()
        if self.audio is None and voice and voice_chat is not None:
            self.audio = voice_chat.AudioIO()

    def _start_listening(self):
        if voice_chat is None:
            print("[chat] Spoken questions need the sounddevice and vosk packages: pip install -r requirements.txt")
            return
        try:
            listener = voice_chat.Listener(None, self._on_wake, self._on_pause, self._on_question)
            listener.audio = self.audio = voice_chat.AudioIO(mic=True)
        except Exception as exc:  # no mic, or the speech model couldn't be downloaded
            print(f"[chat] Spoken questions are off: {exc}")
            return
        self.listening = True
        listener.start()

    # Called from other threads

    def submit(self, strokes, cue=True):
        """Share the latest strokes. With cue=True, also coach on them unless already busy."""
        self._loop.call_soon_threadsafe(self._receive, strokes, cue)

    def join(self, timeout=None):
        """Wait for the current cue or answer to finish."""
        asyncio.run_coroutine_threadsafe(self._drain(), self._loop).result(timeout)

    def close(self):
        if self.audio is not None:
            self.audio.close()

    def _on_wake(self):
        epoch = self.audio.interrupt()  # silence first, from this thread, before any bookkeeping
        self._loop.call_soon_threadsafe(self._start_chat, epoch)

    def _on_pause(self, pcm, draft):
        self._loop.call_soon_threadsafe(self._transcribe_early, pcm, draft)

    def _on_question(self, pcm, draft):
        self._loop.call_soon_threadsafe(self._receive_question, pcm, draft)

    # Everything below runs on the loop

    @property
    def busy(self):
        return self._task is not None and not self._task.done()

    def _receive(self, strokes, cue):
        self._strokes = strokes
        if cue and not self.busy:  # cues never overlap each other or a conversation
            epoch = self.audio.epoch if self.audio else 0
            self._task = self._loop.create_task(self._cue(strokes, epoch))

    def _start_chat(self, epoch):
        interrupted = self._task
        if self.busy:
            interrupted.cancel()
        self._cancel_early()
        self._warmup = self._loop.create_task(self._connect())
        self._question = self._loop.create_future()
        self._task = self._loop.create_task(self._chat(self._question, interrupted, epoch))

    def _cancel_early(self):
        if self._early is not None:
            self._early[1].cancel()
            self._early = None

    def _transcribe_early(self, pcm, draft):
        # Usually the question is over by now, which saves waiting out the rest of the silence
        self._cancel_early()
        self._early = draft, self._loop.create_task(self._transcribe(pcm, draft))

    async def _connect(self):
        # Open the OpenAI connection while the athlete is still talking (saves ~0.5s)
        try:
            await self._llm().models.retrieve(toolbox.CHAT_MODEL)
        except Exception:
            pass  # the real requests report their own errors

    def _receive_question(self, pcm, draft):
        if not self._question.done():
            self._question.set_result((pcm, draft))

    async def _drain(self):
        while self.busy:
            await asyncio.wait({self._task})

    def _analyse(self, strokes):
        # Catch/finish flags for each stroke, averaged so they line up with the averaged curves
        timing = toolbox.average_stroke_timing([s.timing() for s in strokes])
        return toolbox.average_angle_curves([s.poses for s in strokes]), timing

    async def _cue(self, strokes, epoch):
        try:
            self.status = "analyzing"
            curves, timing = await asyncio.to_thread(self._analyse, strokes)
            if curves is None:
                return
            self.last_timing = timing
            if timing and timing.drive_s is not None:
                print(f"[coach] drive {timing.drive_s:.2f}s, recovery {timing.recovery_s:.2f}s")
            self.status = "thinking"
            text, generated = await asyncio.to_thread(
                toolbox.coaching_feedback, *curves, self.use_llm, timing, self.style)
            self.last_feedback = text
            self.cues_given += 1
            print(f"\n[coach{' (AI)' if generated else ''}] {text}\n")
            await self._say(text, epoch)
        finally:
            self.status = "idle"

    async def _chat(self, question, interrupted, epoch):
        if interrupted is not None:
            await asyncio.wait({interrupted})  # let it clean up before taking over the status
        try:
            self.status = "listening"
            print("\n[chat] Listening...")
            pcm, draft = await question
            if pcm is None:
                print("[chat] Didn't hear a question.")
                return
            self.status = "thinking"
            if self._early is not None and self._early[0] == draft:
                transcription = self._early[1]
            else:  # they said more after the last pause
                self._cancel_early()
                transcription = self._transcribe(pcm, draft)
            # The two can overlap: build the stroke context while the question is transcribed
            text, system = await asyncio.gather(transcription, asyncio.to_thread(self._context))
            if not text:  # noise that only sounded like words to Vosk
                print("[chat] Didn't hear a question.")
                return
            print(f"[you] {text}")
            self.questions_asked += 1
            sentences = asyncio.Queue()
            await asyncio.gather(self._answer(text, system, sentences), self._speak(sentences, epoch))
        except Exception as exc:
            print(f"[chat] Couldn't answer that: {exc}")
        finally:
            self.status = "idle"

    def _context(self):
        metrics = None
        if self._strokes:
            curves, timing = self._analyse(self._strokes)
            if curves is not None:
                metrics = toolbox.stroke_metrics(*curves, timing)
        return toolbox.chat_system_prompt(metrics, self.last_feedback, self.style)

    def _llm(self):
        if self._openai is None:
            self._openai = AsyncOpenAI()
        return self._openai

    async def _transcribe(self, pcm, draft):
        clip = io.BytesIO()
        with wave.open(clip, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SAMPLE_RATE)
            f.writeframes(pcm)
        try:
            result = await self._llm().audio.transcriptions.create(
                model=TRANSCRIBE_MODEL, file=("question.wav", clip.getvalue()), language="en")
            return result.text.strip()  # no prompt=: given near-silence, the model repeats it back
        except Exception as exc:
            print(f"[chat] Transcription failed, using the rough one: {exc}")
            return draft

    async def _answer(self, question, system, sentences):
        """Stream the reply, passing each sentence on as soon as it's complete."""
        said, rest = [], ""

        def emit(sentence):
            sentence = toolbox.strip_asterisks(sentence).strip()
            if sentence:
                said.append(sentence)
                self.last_feedback = " ".join(said)
                sentences.put_nowait(sentence + " ")

        try:
            stream = await self._llm().chat.completions.create(
                model=toolbox.CHAT_MODEL, stream=True,
                messages=[{"role": "system", "content": system}, *self._history,
                          {"role": "user", "content": question}])
            async with stream:
                async for chunk in stream:
                    if chunk.choices:
                        rest += chunk.choices[0].delta.content or ""
                        *complete, rest = SENTENCE_END.split(rest)
                        for sentence in complete:
                            emit(sentence)
            emit(rest)
            print(f"\n[coach (AI)] {' '.join(said)}\n")
        finally:
            sentences.put_nowait(None)
            if said:  # kept even if interrupted, so "what do you mean?" makes sense
                self._history.append({"role": "user", "content": question})
                self._history.append({"role": "assistant", "content": " ".join(said)})

    async def _speak(self, sentences, epoch):
        """Speak sentences from the queue until None. Never raises: coaching continues on screen."""
        if not self.voice:
            return

        async def texts():
            while (text := await sentences.get()) is not None:
                self.status = "speaking"
                yield text

        try:
            if self.audio is not None:
                if self._tts is None:
                    # Auth is Application Default Credentials (gcloud auth application-default
                    # login), billed to the ADC quota project; no API key
                    self._tts = texttospeech.TextToSpeechAsyncClient()
                await stream_speech(self._tts, texts(), self.audio, epoch)
            else:
                await asyncio.to_thread(speak_file, "".join([text async for text in texts()]))
        except Exception as exc:
            # e.g. missing key or no network: keep coaching on screen only
            print(f"[coach] Speech failed, continuing without voice: {exc}")
            self.voice = False

    async def _say(self, text, epoch):
        sentences = asyncio.Queue()
        sentences.put_nowait(text)
        sentences.put_nowait(None)
        await self._speak(sentences, epoch)

    def say(self, text):
        """Speak text and wait for it to finish (TTS test)."""
        asyncio.run_coroutine_threadsafe(self._say(text, 0), self._loop).result()


# ------------------Pose------------------

def extract_points(landmarks, side, width, height, smooth, alpha=EMA_ALPHA):
    """Returns (display, canonical) points keyed by right-side landmark ids.

    display: EMA-smoothed pixel points for drawing.
    canonical: the same points mirrored to face right when the left side is
    visible, so they match the right-facing reference strokes.
    """
    ids = prototype.right_pose_list if side == 1 else prototype.left_pose_list
    display, canonical = {}, {}
    for canonical_id, lm_id in zip(prototype.right_pose_list, ids):
        lm = landmarks[lm_id]
        cx, cy = int(lm.x * width), int(lm.y * height)
        if canonical_id in smooth:
            px, py = smooth[canonical_id]
            cx, cy = prototype.exponential_moving_average(cx, cy, px, py, alpha)
        smooth[canonical_id] = (cx, cy)
        display[canonical_id] = (cx, cy)
        canonical[canonical_id] = (cx if side == 1 else width - cx, cy)
    return display, canonical


# ------------------Overlay------------------

def _put_text(img, text, org, scale=0.8, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_overlay(img, display, knee_angle, body_angle, detector, window_len, window_size, coach, side):
    h, w = img.shape[:2]
    if display:
        for i, f in prototype.right_connections:
            cv2.line(img, display[i], display[f], (0, 255, 0), 5)
        for point in display.values():
            cv2.circle(img, point, 10, (255, 0, 0), cv2.FILLED)
        if knee_angle is not None:
            hip, knee, ankle, shoulder = display[24], display[26], display[28], display[12]
            ghost_body_pos = (hip[0], max(0, round(hip[1] - VERT_SCALE * math.dist(hip, shoulder))))
            try:
                prototype.draw_pose_graph(img, hip, knee, ankle, shoulder, ghost_body_pos, knee_angle, body_angle)
            except (ValueError, ZeroDivisionError):
                pass  # degenerate geometry on this frame
    elif side is None:
        _put_text(img, "Please move back so your body is visible", (40, h // 2), 1.0, (0, 0, 255))

    rate = "--" if detector.last_rate is None else f"{detector.last_rate:.1f} spm"
    _put_text(img, f"Strokes: {detector.stroke_count}   Rate: {rate}", (30, 40))
    _put_text(img, f"Window: {window_len}/{window_size}   Coach: {coach.status}", (30, 75))
    if coach.last_feedback:
        lines = textwrap.wrap(coach.last_feedback, 80)[:4]
        top = h - 20 - 32 * len(lines)
        panel = img.copy()
        cv2.rectangle(panel, (0, top - 30), (w, h), (20, 20, 20), cv2.FILLED)
        cv2.addWeighted(panel, 0.6, img, 0.4, 0, img)
        for i, line in enumerate(lines):
            _put_text(img, line, (30, top + 32 * i), 0.75, (180, 255, 180))


# ------------------Main loop------------------

def run(source=0, window=3, headless=False, voice=True, use_llm=True, style=None, listen=False):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {source!r}. On macOS, allow camera access for your terminal/VS Code.")
    is_file = isinstance(source, str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Before Pose: Vosk segfaults if its model is loaded after MediaPipe has started
    coach = Coach(use_llm=use_llm, voice=voice, style=style, listen=listen)
    pose = pose_compat.Pose(min_detection_confidence=0.85, min_tracking_confidence=0.85)
    detector = toolbox.StrokeDetector()
    strokes = deque(maxlen=window)  # sliding window of the most recent valid strokes
    smooth = {}
    side = None
    last_seen = None
    frame_idx = 0
    print("Erg.ai Live Coach running. Press q in the video window to quit.")
    if coach.listening:
        print("Say \"hey erg AI\" at any time to ask a question.")
    try:
        while True:
            success, img = cap.read()
            if not success:
                break
            # Video files use their own clock so results don't depend on processing speed
            timestamp = frame_idx / fps if is_file else time.monotonic()
            frame_idx += 1
            h, w = img.shape[:2]
            img = cv2.resize(img, (FRAME_WIDTH, round(h * FRAME_WIDTH / w)))
            h, w = img.shape[:2]
            results = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), timestamp_ms=timestamp * 1000)

            display = None
            knee_angle = body_angle = None
            if results.pose_landmarks:
                if side is None:
                    visible_side = prototype.determine_right(results)
                    if visible_side != -1:
                        side = visible_side
                        smooth.clear()
                        detector.reset()
                if side is not None:
                    last_seen = timestamp
                    display, canonical = extract_points(results.pose_landmarks.landmark, side, w, h, smooth)
                    try:
                        knee_angle, body_angle = toolbox.calc_angles(display[24], display[26], display[28], display[12])
                    except ZeroDivisionError:
                        pass
                    stroke = detector.update(canonical, timestamp, w)
                    if stroke:
                        strokes.append(stroke)
                        print(f"Stroke {detector.stroke_count}: {stroke.rate:.1f} spm, "
                              f"drive {stroke.drive_s:.2f}s, recovery {stroke.recovery_s:.2f}s")
                        coach.submit(list(strokes), cue=len(strokes) == window)
            if side is not None and timestamp - last_seen > LOST_POSE_RESET_S:
                side = None
                detector.reset()

            if not headless:
                draw_overlay(img, display, knee_angle, body_angle, detector, len(strokes), window, coach, side)
                cv2.imshow("Erg.ai Live Coach", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        pose.close()
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
    coach.join()  # let the last cue finish
    coach.close()
    return {"strokes": detector.stroke_count, "cues": coach.cues_given, "questions": coach.questions_asked}


def main():
    parser = argparse.ArgumentParser(description="Erg.ai real-time voice coach")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--video", help="analyze a video file instead of the camera")
    parser.add_argument("--window", type=int, default=3, help="strokes averaged per cue (default 3)")
    parser.add_argument("--style", help="name of a saved stroke style; skips the add-a-style prompt")
    parser.add_argument("--headless", action="store_true", help="don't open a video window")
    parser.add_argument("--no-voice", action="store_true", help="print cues instead of speaking them")
    parser.add_argument("--no-mic", action="store_true", help="don't listen for \"hey erg AI\" questions")
    parser.add_argument("--offline", action="store_true", help="use local feedback instead of OpenAI (also turns off questions)")
    parser.add_argument("--say", help="just speak this text (TTS test) and exit")
    args = parser.parse_args()

    if args.say:
        Coach().say(args.say)
        return
    style = None
    if args.style:
        try:
            style = stroke_styles.find_style(args.style)
        except ValueError as exc:
            parser.error(str(exc))
    elif not args.headless and not args.offline:  # offline cues don't use a style
        style = stroke_styles.prompt_for_style()
    if style:
        print(f"Coaching towards the '{style['name']}' stroke style.")
    summary = run(
        source=args.video if args.video else args.camera,
        window=args.window,
        headless=args.headless,
        voice=not args.no_voice,
        use_llm=not args.offline,
        style=style,
        listen=not args.no_mic and not args.offline and bool(os.environ.get("OPENAI_API_KEY")),
    )
    print(f"Done: {summary['strokes']} strokes, {summary['cues']} cues, {summary['questions']} questions.")


if __name__ == "__main__":
    main()
