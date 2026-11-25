"""Azure Speech TranslationRecognizer (en-US -> vi) fed from a PushAudioInputStream.

SDK callbacks fire on SDK threads; we hop them onto the asyncio loop via an asyncio.Queue.
"""

import asyncio
import logging
from dataclasses import dataclass

import azure.cognitiveservices.speech as speechsdk

from .config import settings

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
TICKS_PER_MS = 10_000  # Azure offsets/durations are in 100ns ticks


@dataclass
class SpeechEvent:
    kind: str  # 'partial' | 'final' | 'error' | 'stopped'
    en: str = ""
    vi: str = ""
    start_ms: int = 0
    end_ms: int = 0
    detail: str = ""
    generation: int = 0  # recognizer instance; offsets reset per instance


class TranslationStream:
    """One live recognizer. Call start(), write() PCM16 mono 16kHz chunks, stop()."""

    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue, generation: int):
        self.loop = loop
        self.queue = queue
        self.generation = generation
        self.stream: speechsdk.audio.PushAudioInputStream | None = None
        self.recognizer: speechsdk.translation.TranslationRecognizer | None = None
        self.closed = False

    def _emit(self, ev: SpeechEvent) -> None:
        ev.generation = self.generation
        self.loop.call_soon_threadsafe(self.queue.put_nowait, ev)

    def _build(self) -> None:
        cfg = speechsdk.translation.SpeechTranslationConfig(
            subscription=settings.speech_key, region=settings.speech_region
        )
        cfg.speech_recognition_language = "en-US"
        cfg.add_target_language("vi")
        if settings.segmentation_silence_ms:
            cfg.set_property(
                speechsdk.PropertyId.Speech_SegmentationSilenceTimeoutMs,
                str(settings.segmentation_silence_ms),
            )
        fmt = speechsdk.audio.AudioStreamFormat(
            samples_per_second=SAMPLE_RATE, bits_per_sample=16, channels=1
        )
        self.stream = speechsdk.audio.PushAudioInputStream(stream_format=fmt)
        audio_cfg = speechsdk.audio.AudioConfig(stream=self.stream)
        rec = speechsdk.translation.TranslationRecognizer(
            translation_config=cfg, audio_config=audio_cfg
        )

        def span(result) -> tuple[int, int]:
            start = int(result.offset // TICKS_PER_MS)
            return start, start + int(result.duration // TICKS_PER_MS)

        def on_recognizing(evt) -> None:
            r = evt.result
            if r.text:
                s, e = span(r)
                self._emit(SpeechEvent("partial", r.text, r.translations.get("vi", ""), s, e))

        def on_recognized(evt) -> None:
            r = evt.result
            if r.reason == speechsdk.ResultReason.TranslatedSpeech and r.text.strip():
                s, e = span(r)
                self._emit(SpeechEvent("final", r.text, r.translations.get("vi", ""), s, e))

        def on_canceled(evt) -> None:
            reason = getattr(evt, "reason", None)
            if reason == speechsdk.CancellationReason.EndOfStream or self.closed:
                return
            detail = getattr(evt, "error_details", "") or str(reason)
            log.warning("Speech canceled: %s", detail)
            self._emit(SpeechEvent("error", detail=detail))

        def on_stopped(_evt) -> None:
            if not self.closed:
                self._emit(SpeechEvent("stopped"))

        rec.recognizing.connect(on_recognizing)
        rec.recognized.connect(on_recognized)
        rec.canceled.connect(on_canceled)
        rec.session_stopped.connect(on_stopped)
        self.recognizer = rec

    async def start(self) -> None:
        self._build()
        assert self.recognizer is not None
        await asyncio.to_thread(lambda: self.recognizer.start_continuous_recognition_async().get())

    def write(self, pcm: bytes) -> None:
        if self.stream is not None and not self.closed:
            self.stream.write(pcm)

    async def stop(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.stream is not None:
                self.stream.close()
            if self.recognizer is not None:
                rec = self.recognizer
                await asyncio.wait_for(
                    asyncio.to_thread(lambda: rec.stop_continuous_recognition_async().get()),
                    timeout=5,
                )
        except Exception as e:  # noqa: BLE001 - shutting down, nothing useful to do
            log.debug("Speech stop error: %s", e)
