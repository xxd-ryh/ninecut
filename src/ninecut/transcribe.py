"""Transcribers: video/audio -> Transcript (sentence-aligned, word-level).

Two implementations:
- MockTranscriber: deterministic, script-driven - powers tests and the
  reproducible eval suite with zero downloads.
- FasterWhisperTranscriber: real ASR via faster-whisper (optional extra).
  Sentence alignment is shared so both produce identical schema.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .models import Sentence, Transcript, Word

# CN/EN sentence-terminal punctuation
_TERMINALS = re.compile(r"([。！？!?…]+|[.]{2,}|[,，;；])")


def words_to_sentences(words: list[Word], max_len: int = 24) -> list[Sentence]:
    """Shared sentence alignment: split on terminal punctuation, then on
    length. Chinese has no spaces - the length split keeps subtitles sane."""
    sentences: list[Sentence] = []
    cur: list[Word] = []

    def flush() -> None:
        if not cur:
            return
        text = "".join(w.text for w in cur)
        sentences.append(Sentence(text=text, start=cur[0].start,
                                  end=cur[-1].end, words=list(cur)))
        cur.clear()

    for w in words:
        cur.append(w)
        text = "".join(x.text for x in cur)
        if _TERMINALS.search(w.text):
            flush()
        elif len(text) >= max_len:
            flush()
    flush()
    return sentences


class Transcriber(ABC):
    id: str = "transcriber"

    @abstractmethod
    def transcribe(self, media_path: str, language: str = "zh",
                   hotwords: list[str] | None = None) -> Transcript:
        """Produce a Transcript with word-level timestamps."""


class MockTranscriber(Transcriber):
    """Deterministic transcriber for tests/CI/eval. Reads a script file:
    one sentence per line, spoken at ~4 chars/second pacing."""

    id = "mock"

    def __init__(self, script_path: str, chars_per_second: float = 4.0):
        self.script_path = script_path
        self.cps = chars_per_second

    def transcribe(self, media_path: str, language: str = "zh",
                   hotwords: list[str] | None = None) -> Transcript:
        with open(self.script_path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        sentences: list[Sentence] = []
        t = 0.0
        for text in lines:
            dur = max(1.0, len(text) / self.cps)
            words: list[Word] = []
            # evenly distribute characters as word timestamps
            n = max(1, len(text))
            step = dur / n
            for i, ch in enumerate(text):
                words.append(Word(text=ch, start=t + i * step,
                                  end=t + (i + 1) * step))
            sentences.append(Sentence(text=text, start=t, end=t + dur,
                                      words=words))
            t += dur
        return Transcript(source=self.id, language=language, duration=t,
                          sentences=sentences,
                          hotwords=list(hotwords or []))


class FasterWhisperTranscriber(Transcriber):
    """Real transcription via faster-whisper. Imported lazily so the base
    install stays dependency-free."""

    id = "faster-whisper"

    def __init__(self, model_size: str = "small", device: str = "auto",
                 compute_type: str = "auto"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore
            self._model = WhisperModel(self.model_size,
                                       device=self.device,
                                       compute_type=self.compute_type)
        return self._model

    def transcribe(self, media_path: str, language: str = "zh",
                   hotwords: list[str] | None = None) -> Transcript:
        model = self._load()
        segments, info = model.transcribe(
            media_path, language=language, word_timestamps=True,
            hotwords=" ".join(hotwords) if hotwords else None,
            vad_filter=True)
        sentences = words_to_sentences(
            [Word(text=w.word.strip(), start=w.start, end=w.end)
             for seg in segments for w in (seg.words or [])])
        return Transcript(source=self.id,
                          language=info.language or language,
                          duration=info.duration,
                          sentences=sentences,
                          hotwords=list(hotwords or []))
