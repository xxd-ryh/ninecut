"""Core data models. Every artifact is a plain JSON-serializable dict-shaped
dataclass: inspectable, diffable, and stable across runs."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


# ---------- transcription ----------

@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Sentence:
    """A sentence-aligned chunk of the transcript (better than raw words
    for subtitle work; derived from words + punctuation/heuristics)."""
    text: str
    start: float
    end: float
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    source: str          # transcriber id
    language: str
    duration: float
    sentences: list[Sentence] = field(default_factory=list)
    hotwords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Transcript":
        sents = []
        for s in d.get("sentences", []):
            words = [Word(**w) for w in s.get("words", [])]
            sents.append(Sentence(text=s["text"], start=s["start"],
                                  end=s["end"], words=words))
        return cls(source=d["source"], language=d["language"],
                   duration=d["duration"], sentences=sents,
                   hotwords=d.get("hotwords", []))


# ---------- highlight detection ----------

@dataclass
class Highlight:
    """A candidate clip: time range + why it scored."""
    start: float
    end: float
    score: float
    hook: str = ""          # first-sentence hook text (the 3-second grab)
    reasons: dict[str, float] = field(default_factory=dict)  # subscores
    sentence_ids: list[int] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------- reframing ----------

@dataclass
class CropKeyframe:
    t: float
    cx: float          # crop center x in source pixels
    cy: float          # crop center y in source pixels
    confidence: float = 1.0


@dataclass
class ReframePlan:
    """The vertical reframing decision for one highlight - a plan, not a
    video: inspectable before any pixels move."""
    output_w: int
    output_h: int
    source_w: int
    source_h: int
    keyframes: list[CropKeyframe] = field(default_factory=list)
    strategy: str = "center"    # center | tracker | fixed
    out_of_frame_rate: float = 0.0   # measured on eval, target <= 5%

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------- subtitles ----------

@dataclass
class SubLine:
    start: float
    end: float
    text: str


@dataclass
class SubtitleTrack:
    lines: list[SubLine] = field(default_factory=list)
    style_name: str = "default"
    max_chars_per_line: int = 16   # CN-friendly default

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------- render ----------

@dataclass
class RenderJob:
    """What the renderer WILL do - a plan you can audit before rendering."""
    source: str
    output: str
    start: float
    end: float
    reframe: ReframePlan | None = None
    subtitles: SubtitleTrack | None = None
    ffmpeg_args: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def dump_json(obj: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
