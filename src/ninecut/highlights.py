"""Highlight detection: transcript + rules (+ optional LLM) -> candidates.

Scoring is deterministic and multi-dimensional so the eval suite can
measure the P0 acceptance criterion: >=70% of clips must open with a hook
in their first 3 seconds. Every score carries its subscores - no magic.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .models import Highlight, Transcript

# hook patterns: what makes the first sentence of a clip grab attention
_HOOK_PATTERNS = [
    (re.compile(r"^(你|你们|很多人|大家|大多数人|90%的)", re.IGNORECASE), 0.30,
     "direct-address"),
    (re.compile(r"(千万别|千万不要|别再|不要再|一定不要)", re.IGNORECASE), 0.30,
     "warning"),
    (re.compile(r"(最|第一|唯一|核心|关键|重点|秘诀|秘密|真相)", re.IGNORECASE), 0.25,
     "superlative"),
    (re.compile(r"(为什么|怎么|如何|什么|何时|谁|吗|呢)\s*[？?。]?", re.IGNORECASE), 0.25,
     "question"),
    (re.compile(r"(我花了|我曾经|去年|上个月|上週|刚开始)", re.IGNORECASE), 0.20,
     "story-opener"),
    (re.compile(r"\d+(万|千|%|倍|块|元|年|天|小时|分钟)", re.IGNORECASE), 0.20,
     "concrete-number"),
]
# anti-hooks: openings that make a clip feel cold
_COLD_PATTERNS = [
    re.compile(r"^(那|然后|所以|而且|就是说|嗯|啊|对)", re.IGNORECASE),
    re.compile(r"(上期|上一集|我们之前)", re.IGNORECASE),
]


class HighlightScorer(ABC):
    id: str = "scorer"

    @abstractmethod
    def detect(self, transcript: Transcript, clip_min: float, clip_max: float,
               max_clips: int = 10) -> list[Highlight]:
        """Return scored candidate clips, best first."""


class HeuristicScorer(HighlightScorer):
    """Deterministic scorer over the transcript: sliding windows scored on
    hook strength / completeness / emotion / info density."""

    id = "heuristic"

    def __init__(self, window_step: float = 5.0):
        self.window_step = window_step

    def detect(self, transcript: Transcript, clip_min: float,
               clip_max: float, max_clips: int = 10) -> list[Highlight]:
        sents = transcript.sentences
        if not sents:
            return []
        t0, t1 = sents[0].start, sents[-1].end
        candidates: list[Highlight] = []

        start = t0
        while start + clip_min <= t1:
            end = min(start + clip_max, t1)
            for target in (clip_max, (clip_min + clip_max) / 2):
                end = min(start + target, t1)
                if end - start < clip_min:
                    continue
                seg = [s for s in sents if s.end > start and s.start < end]
                if len(seg) < 2:
                    continue
                h = self._score_window(start, end, seg, transcript)
                candidates.append(h)
            start += self.window_step

        # non-max suppression: drop overlapping lower scorers
        candidates.sort(key=lambda h: -h.score)
        kept: list[Highlight] = []
        for h in candidates:
            if any(_overlap(h, k) > 0.35 for k in kept):
                continue
            kept.append(h)
            if len(kept) >= max_clips:
                break
        kept.sort(key=lambda h: h.start)
        return kept

    def _score_window(self, start: float, end: float,
                      seg: list, transcript: Transcript) -> Highlight:
        first_text = seg[0].text
        hook_score, hook_label = self._hook_score(first_text)
        complete = 1.0 if re.search(r"[。！？.!?]$", seg[-1].text) else 0.5
        emotion = self._emotion_score(seg)
        density = min(1.0, len("".join(s.text for s in seg)) / (end - start) / 8.0)
        total = (0.40 * hook_score + 0.25 * complete
                 + 0.20 * emotion + 0.15 * density)
        h = Highlight(start=start, end=end, score=round(total, 4),
                      hook=first_text[:40],
                      reasons={"hook": round(hook_score, 3),
                               "complete": round(complete, 3),
                               "emotion": round(emotion, 3),
                               "density": round(density, 3),
                               "hook_label": 0.0})
        h.reasons["hook_label"] = hook_label
        return h

    @staticmethod
    def _hook_score(text: str) -> tuple[float, str]:
        score, label = 0.0, "none"
        for rx, w, lab in _HOOK_PATTERNS:
            if rx.search(text):
                score += w
                label = lab
        for rx in _COLD_PATTERNS:
            if rx.search(text):
                score -= 0.35
                label = "cold-open"
        return max(0.0, min(1.0, score)), label

    @staticmethod
    def _emotion_score(seg: list) -> float:
        text = "".join(s.text for s in seg)
        ex = text.count("！") + text.count("!")
        q = text.count("？") + text.count("?")
        return min(1.0, 0.2 * ex + 0.15 * q)


class LLMScorer(HighlightScorer):
    """LLM-based scoring via an OpenAI-compatible endpoint. Output is
    validated against the transcript timeline - hallucinated ranges are
    clamped, never trusted blindly."""

    id = "llm"

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def detect(self, transcript: Transcript, clip_min: float,
               clip_max: float, max_clips: int = 10) -> list[Highlight]:
        lines = [f"[{i}] {s.start:.1f}-{s.end:.1f} {s.text}"
                 for i, s in enumerate(transcript.sentences)]
        prompt = (
            "You are a short-video editor. Pick the most engaging "
            f"self-contained moments (each {clip_min:.0f}-{clip_max:.0f}s). "
            "Return STRICT JSON: [{start, end, score(0-1), hook}] using "
            "the sentence timeline numbers. Max "
            f"{max_clips} clips.\n\nTIMELINE:\n" + "\n".join(lines)
        )
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3)
        return self._parse(resp.choices[0].message.content,
                           transcript, clip_min, clip_max, max_clips)

    def _parse(self, text: str, transcript: Transcript,
               clip_min: float, clip_max: float,
               max_clips: int) -> list[Highlight]:
        import json
        start_i, end_i = text.find("["), text.rfind("]")
        if start_i == -1 or end_i == -1:
            return []
        try:
            items = json.loads(text[start_i:end_i + 1])
        except json.JSONDecodeError:
            return []
        t0 = transcript.sentences[0].start if transcript.sentences else 0.0
        t1 = transcript.sentences[-1].end if transcript.sentences else 0.0
        out: list[Highlight] = []
        for it in items[:max_clips]:
            if not isinstance(it, dict):
                continue
            s = max(t0, min(float(it.get("start", 0)), t1 - clip_min))
            e = max(s + clip_min, min(float(it.get("end", 0)), t1))
            e = min(e, s + clip_max)
            seg = [x for x in transcript.sentences
                   if x.end > s and x.start < e]
            hook = HeuristicScorer._hook_score(seg[0].text if seg else "")[0]
            score = max(0.0, min(1.0, float(it.get("score", 0.5))))
            out.append(Highlight(start=round(s, 2), end=round(e, 2),
                                 score=round(0.5 * score + 0.5 * hook, 4),
                                 hook=str(it.get("hook", ""))[:40],
                                 sentence_ids=[]))
        out.sort(key=lambda h: -h.score)
        return out


def _overlap(a: Highlight, b: Highlight) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    return inter / min(a.duration, b.duration)
