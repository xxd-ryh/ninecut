"""Core pipeline tests: transcript, highlights, reframe, subtitles."""
from __future__ import annotations

import os

import pytest

from ninecut.highlights import HeuristicScorer
from ninecut.models import Highlight, Sentence, Transcript, Word
from ninecut.presets import PRESETS, get_preset
from ninecut.subs import build_track, slice_lines, validate_track
from ninecut.transcribe import MockTranscriber, words_to_sentences


def sample_script(tmp_path) -> str:
    p = os.path.join(tmp_path, "script.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join([
            "很多人问我怎么坚持日更的",
            "其实方法特别简单",
            "90%的人都把顺序搞反了！",
            "先想清楚你要谁看",
            "然后再决定拍什么",
            "那我们今天就聊三个核心原则",
            "第一个原则是钩子前置",
            "你只有三秒钟抓住观众",
            "所以开头千万不要铺垫",
            "直接抛出最反常识的结论！",
            "我花了两年才明白这个道理",
            "为什么大多数人做不到呢",
        ]))
    return p


def fake_transcript() -> Transcript:
    """Hand-built transcript with controlled times (5s sentences)."""
    texts = ["很多人问我怎么坚持日更的", "其实方法特别简单",
             "90%的人都把顺序搞反了！", "先想清楚你要谁看",
             "然后再决定拍什么", "那我们今天就聊三个核心原则",
             "第一个原则是钩子前置", "你只有三秒钟抓住观众",
             "所以开头千万不要铺垫", "直接抛出最反常识的结论！"]
    sents = []
    for i, t in enumerate(texts):
        sents.append(Sentence(text=t, start=i * 5.0, end=i * 5.0 + 5.0))
    return Transcript(source="mock", language="zh", duration=50.0,
                      sentences=sents)


class TestTranscribe:
    def test_mock_deterministic_and_sentence_aligned(self, tmp_path):
        script = sample_script(tmp_path)
        t1 = MockTranscriber(script).transcribe("x.mp4")
        t2 = MockTranscriber(script).transcribe("x.mp4")
        assert t1.duration > 0
        assert len(t1.sentences) == len(t2.sentences)
        assert [s.text for s in t1.sentences] == \
            [s.text for s in t2.sentences]
        for s in t1.sentences:
            assert s.words  # word-level timestamps present
            assert s.start < s.end

    def test_words_to_sentences_splits_on_terminals(self):
        words = [Word(text=c, start=i * 0.2, end=i * 0.2 + 0.2)
                 for i, c in enumerate("先想清楚你要谁看。然后再拍什么！")]
        sents = words_to_sentences(words)
        assert len(sents) == 2
        assert sents[0].text.endswith("看。")


class TestHighlights:
    def test_finds_clips_within_bounds(self):
        tr = fake_transcript()
        clips = HeuristicScorer().detect(tr, clip_min=10, clip_max=20,
                                         max_clips=5)
        assert clips
        for c in clips:
            assert 10 <= c.duration <= 20.5
            assert c.end <= tr.duration + 0.5
        # sorted by start, no heavy overlap
        for a, b in zip(clips, clips[1:]):
            assert b.start >= a.start - 0.5

    def test_hook_patterns_scored(self):
        hook, label = HeuristicScorer._hook_score("90%的人都把顺序搞反了！")
        assert hook >= 0.20 and label == "concrete-number"
        hook2, label2 = HeuristicScorer._hook_score("那然后我们就开始了")
        assert hook2 == 0.0 and label2 == "cold-open"

    def test_every_score_has_subscores(self):
        tr = fake_transcript()
        clips = HeuristicScorer().detect(tr, clip_min=10, clip_max=20)
        for c in clips:
            for key in ("hook", "complete", "emotion", "density"):
                assert key in c.reasons


class TestSubtitles:
    def test_no_line_exceeds_max_chars(self):
        tr = fake_transcript()
        preset = get_preset("douyin")
        clip = Highlight(start=0, end=20, score=1.0)
        track = build_track(clip, tr, preset)
        assert track.lines
        issues = validate_track(track, preset)
        assert issues == [], issues

    def test_no_banned_leading_punct(self):
        lines = slice_lines([(type("S", (), {"start": 0, "end": 4,
                                             "words": [], "text": t}))()
                             for t in [""]], 0, 0, 13, 2)  # degenerate safe
        lines = slice_lines(
            [Sentence(text=t, start=i * 3, end=i * 3 + 3)
             for i, t in enumerate(["你只有三秒钟抓住观众",
                                    "，所以开头不要铺垫",
                                    "直接抛出结论！"])],
            0, 10, 13, 2)
        for ln in lines:
            assert not ln.text.startswith("，")
            assert not ln.text.startswith("。")

    def test_relative_timing(self):
        tr = fake_transcript()
        preset = get_preset("douyin")
        clip = Highlight(start=10, end=25, score=1.0)
        track = build_track(clip, tr, preset)
        for ln in track.lines:
            assert ln.start >= 0.0
            assert ln.end > ln.start

    def test_all_presets_sane(self):
        for pid, p in PRESETS.items():
            assert p.width > 0 and p.height > 0
            assert p.width != p.height  # vertical or square-ish, not 16:9
            assert p.height > p.width   # all vertical
            assert p.margin_v > 0
            assert 8 <= p.max_chars_per_line <= 20
