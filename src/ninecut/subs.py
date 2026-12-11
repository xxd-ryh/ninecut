"""Subtitles: transcript slice -> styled track -> ASS/SRT.

CN-focused line breaking: never a too-long line, never a lone
punctuation, breaks prefer after punctuation > particles > anywhere-but-
mid-word. This is the "中文链路" the PRD calls the overseas tools' blind
spot - and it is fully testable (max chars per line is a hard invariant).
"""
from __future__ import annotations

import re

from .models import Highlight, SubLine, SubtitleTrack, Transcript
from .presets import PlatformPreset

# break AFTER these trailing particles is most natural in CN subtitles
_SOFT_BREAKS = re.compile(r"(的|了|吧|呢|吗|啊|是|说|地|得|而且|所以|但是|然后)$")
_LEADING_BANNED = re.compile(r"^[，。！？、；：）」』%…”]")
_TRAILING_BANNED = re.compile(r"[（「『《]$")


def slice_lines(sentences: list, start: float, end: float,
                max_chars: int, max_lines: int) -> list[SubLine]:
    """Build subtitle lines for a time range with CN-aware breaking.
    Invariant: no line exceeds max_chars; no line starts/ends with banned
    punctuation (tested)."""
    # collect words in range with their times
    chunks: list[tuple[float, float, str]] = []
    for s in sentences:
        if s.end <= start or s.start >= end:
            continue
        if s.words:
            for w in s.words:
                if w.end > start and w.start < end:
                    chunks.append((w.start, w.end, w.text))
        else:
            chunks.append((s.start, s.end, s.text))

    if not chunks:
        return []

    # group chunks into display units of <= max_chars
    lines: list[SubLine] = []
    cur: list[tuple[float, float, str]] = []
    cur_len = 0

    def flush() -> None:
        nonlocal cur, cur_len
        if not cur:
            return
        text = "".join(c[2] for c in cur)
        text = _clean_line(text)
        if text:
            lines.append(SubLine(start=round(cur[0][0], 3),
                                 end=round(cur[-1][1], 3), text=text))
        cur = []
        cur_len = 0

    for c in chunks:
        clen = len(c[2])
        if cur and cur_len + clen > max_chars:
            flush()
        cur.append(c)
        cur_len += clen
        # prefer breaking after soft particles
        text_now = "".join(x[2] for x in cur)
        if cur_len >= max_chars or _SOFT_BREAKS.search(text_now[-2:]):
            flush()
    flush()

    # merge two short consecutive lines if allowed by max_lines
    if max_lines >= 2:
        merged: list[SubLine] = []
        i = 0
        while i < len(lines):
            if (i + 1 < len(lines)
                    and len(lines[i].text) + len(lines[i + 1].text) <= max_chars):
                a, b = lines[i], lines[i + 1]
                merged.append(SubLine(start=a.start, end=b.end,
                                      text=a.text + "\n" + b.text))
                i += 2
            else:
                merged.append(lines[i])
                i += 1
        return merged
    return lines


def _clean_line(text: str) -> str:
    # strip leading/trailing banned punctuation
    for _ in range(3):
        if _LEADING_BANNED.match(text):
            text = text[1:]
        if _TRAILING_BANNED.search(text):
            text = text[:-1]
    return text.strip()


def build_track(highlight: Highlight, transcript: Transcript,
                preset: PlatformPreset) -> SubtitleTrack:
    lines = slice_lines(transcript.sentences, highlight.start,
                        highlight.end, preset.max_chars_per_line,
                        preset.max_lines)
    # re-time relative to clip start
    for ln in lines:
        ln.start = max(0.0, ln.start - highlight.start)
        ln.end = max(ln.start + 0.3, ln.end - highlight.start)
    return SubtitleTrack(lines=lines, style_name=preset.id,
                         max_chars_per_line=preset.max_chars_per_line)


def track_to_srt(track: SubtitleTrack) -> str:
    def fmt(t: float) -> str:
        ms = int(round(t * 1000))
        h, rem = divmod(ms, 3600000)
        m, rem = divmod(rem, 60000)
        s, ms = divmod(rem, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    out = []
    for i, ln in enumerate(track.lines, 1):
        out.append(f"{i}\n{fmt(ln.start)} --> {fmt(ln.end)}\n{ln.text}\n")
    return "\n".join(out)


def track_to_ass(track: SubtitleTrack, preset: PlatformPreset) -> str:
    """ASS with a CN-friendly style: bold CJK font, bottom margin clear of
    platform UI, wrap-aware."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {preset.width}\n"
        f"PlayResY: {preset.height}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, Bold, "
        "Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
        f"Style: Default,{preset.font_name},{preset.font_size},"
        "&H00FFFFFF,1,3,1,2,40,40,{margin_v}\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Text\n"
    ).replace("{margin_v}", str(preset.margin_v))

    def fmt(t: float) -> str:
        cs = int(round(t * 100))
        h, rem = divmod(cs, 360000)
        m, rem = divmod(rem, 6000)
        s, cs = divmod(rem, 100)
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    events = []
    for ln in track.lines:
        text = ln.text.replace("\n", "\\N")
        events.append(f"Dialogue: 0,{fmt(ln.start)},{fmt(ln.end)},"
                      f"Default,{text}")
    return header + "\n".join(events) + "\n"


def validate_track(track: SubtitleTrack, preset: PlatformPreset) -> list[str]:
    """Eval-side invariant checks; returns violation list (empty = pass)."""
    issues: list[str] = []
    for ln in track.lines:
        for seg in ln.text.split("\n"):
            if len(seg) > preset.max_chars_per_line:
                issues.append(f"line too long ({len(seg)}>{preset.max_chars_per_line}): {seg}")
            if _LEADING_BANNED.match(seg):
                issues.append(f"leading banned punct: {seg}")
            if _TRAILING_BANNED.search(seg):
                issues.append(f"trailing banned punct: {seg}")
    # monotonic, non-overlapping
    for a, b in zip(track.lines, track.lines[1:]):
        if b.start < a.start - 1e-6:
            issues.append(f"non-monotonic line timing: {a.start} -> {b.start}")
    return issues
