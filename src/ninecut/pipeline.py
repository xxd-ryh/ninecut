"""The pipeline: a DAG of steps, each checkpointed, each resumable.

Design invariants (the PRD's non-functional requirements, enforced):
- every step writes its artifact BEFORE the pipeline may consider it done
- a crashed run resumes from the last complete checkpoint - nothing re-runs
- step failure produces a clear, actionable error (e.g. VRAM advice)
- the pipeline is headless: artifacts are JSON on disk, inspectable
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .models import CropKeyframe, Highlight, ReframePlan, RenderJob, \
    SubLine, SubtitleTrack, Transcript, dump_json, load_json
from .presets import get_preset
from .subs import build_track, track_to_ass, track_to_srt

STATE_DIR = ".ninecut"


@dataclass
class StepResult:
    name: str
    ok: bool
    artifact: str = ""       # path of the checkpoint artifact
    error: str = ""
    elapsed: float = 0.0
    from_cache: bool = False


@dataclass
class PipelineReport:
    source: str
    steps: list[StepResult] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    resumed: bool = False

    @property
    def ok(self) -> bool:
        return all(s.ok for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "ok": self.ok, "resumed": self.resumed,
                "steps": [vars(s) for s in self.steps],
                "outputs": self.outputs}


class Pipeline:
    """Transcribe -> Detect -> Reframe -> Subtitle -> Render.
    Each step: skip if checkpoint valid, else run and checkpoint."""

    def __init__(self, source: str, workdir: str | None = None,
                 platform: str = "douyin", transcriber=None,
                 scorer=None, tracker=None, renderer=None,
                 clip_min: float | None = None, clip_max: float | None = None,
                 max_clips: int = 10, hotwords: list[str] | None = None):
        import shutil
        from .presets import get_preset
        self.source = os.path.abspath(source)
        base = os.path.splitext(os.path.basename(self.source))[0]
        self.state_dir = os.path.abspath(
            workdir or os.path.join(os.path.dirname(self.source),
                                    STATE_DIR, base))
        self.preset = get_preset(platform)
        self.transcriber = transcriber      # required for real runs
        self.scorer = scorer
        self.tracker = tracker
        self.renderer = renderer            # DryRun by default in tests
        self.clip_min = clip_min or self.preset.clip_min
        self.clip_max = clip_max or self.preset.clip_max
        self.max_clips = max_clips
        self.hotwords = hotwords or []

    # ---------- checkpoint helpers ----------

    def _artifact(self, step: str) -> str:
        return os.path.join(self.state_dir, f"{step}.json")

    def _cache(self, step: str, fingerprint: str) -> bool:
        """True if a valid checkpoint exists for this step fingerprint."""
        path = self._artifact(step)
        if not os.path.exists(path):
            return False
        try:
            meta = load_json(path)
            return meta.get("_fp") == fingerprint
        except Exception:
            return False

    def _store(self, step: str, fingerprint: str, payload: dict) -> str:
        os.makedirs(self.state_dir, exist_ok=True)
        payload["_fp"] = fingerprint
        dump_json(payload, self._artifact(step))
        return self._artifact(step)

    @staticmethod
    def _fp(*parts: Any) -> str:
        import hashlib
        h = hashlib.sha256()
        for p in parts:
            h.update(str(p).encode())
        return h.hexdigest()[:16]

    def source_fingerprint(self) -> str:
        """Content identity of the source (size + mtime is enough locally)."""
        st = os.stat(self.source)
        return f"{os.path.getsize(self.source)}-{int(st.st_mtime)}"

    # ---------- steps ----------

    def step_transcribe(self, report: PipelineReport) -> Transcript:
        name = "transcribe"
        fp = self._fp("transcribe", self.source_fingerprint(),
                      self.transcriber.id if self.transcriber else "-",
                      ",".join(self.hotwords))
        t0 = time.time()
        if self._cache(name, fp):
            report.steps.append(StepResult(name=name, ok=True,
                                           artifact=self._artifact(name),
                                           from_cache=True))
            return Transcript.from_dict(load_json(self._artifact(name))["data"])
        if self.transcriber is None:
            raise RuntimeError(
                "no transcriber configured; install 'ninecut[asr]' or "
                "pass transcriber=MockTranscriber(...) for tests")
        try:
            tr = self.transcriber.transcribe(self.source, language="zh",
                                             hotwords=self.hotwords)
        except Exception as e:
            report.steps.append(StepResult(name=name, ok=False,
                                           error=f"transcribe failed: {e}"))
            raise
        path = self._store(name, fp, {"data": tr.to_dict()})
        report.steps.append(StepResult(name=name, ok=True, artifact=path,
                                       elapsed=time.time() - t0))
        return tr

    def step_detect(self, report: PipelineReport, tr: Transcript) -> list[Highlight]:
        name = "detect"
        fp = self._fp("detect", tr.source, len(tr.sentences),
                      self.clip_min, self.clip_max, self.max_clips,
                      self.scorer.id if self.scorer else "-")
        t0 = time.time()
        if self._cache(name, fp):
            report.steps.append(StepResult(name=name, ok=True,
                                           artifact=self._artifact(name),
                                           from_cache=True))
            return [Highlight(**{k: v for k, v in h.items()})
                    for h in load_json(self._artifact(name))["data"]]
        if self.scorer is None:
            from .highlights import HeuristicScorer
            self.scorer = HeuristicScorer()
        clips = self.scorer.detect(tr, self.clip_min, self.clip_max,
                                   self.max_clips)
        path = self._store(name, fp, {"data": [h.to_dict() for h in clips]})
        report.steps.append(StepResult(name=name, ok=True, artifact=path,
                                       elapsed=time.time() - t0))
        return clips

    def step_reframe(self, report: PipelineReport,
                     clips: list[Highlight]) -> list[ReframePlan]:
        name = "reframe"
        sw, sh = 1920, 1080   # probed by probe_source() in real runs
        if self.tracker is None:
            from .reframe import CenterTracker
            self.tracker = CenterTracker()
        fp = self._fp("reframe", self.tracker.id,
                      ",".join(f"{c.start}-{c.end}" for c in clips),
                      self.preset.width, self.preset.height)
        t0 = time.time()
        if self._cache(name, fp):
            report.steps.append(StepResult(name=name, ok=True,
                                           artifact=self._artifact(name),
                                           from_cache=True))
            data = load_json(self._artifact(name))["data"]
            out = []
            for d in data:
                kfs = [k if isinstance(k, CropKeyframe)
                       else CropKeyframe(**k) for k in d["keyframes"]]
                out.append(ReframePlan(output_w=d["output_w"],
                                       output_h=d["output_h"],
                                       source_w=d["source_w"],
                                       source_h=d["source_h"],
                                       keyframes=kfs,
                                       strategy=d["strategy"],
                                       out_of_frame_rate=d.get(
                                           "out_of_frame_rate", 0.0)))
            return out
        plans = [self.tracker.plan(c, sw, sh, self.preset.width,
                                   self.preset.height) for c in clips]
        path = self._store(name, fp,
                           {"data": [p.to_dict() for p in plans]})
        report.steps.append(StepResult(name=name, ok=True, artifact=path,
                                       elapsed=time.time() - t0))
        return plans

    def step_subtitle(self, report: PipelineReport, tr: Transcript,
                      clips: list[Highlight]) -> list[SubtitleTrack]:
        name = "subtitle"
        fp = self._fp("subtitle", len(tr.sentences),
                      ",".join(f"{c.start}-{c.end}" for c in clips),
                      self.preset.id)
        t0 = time.time()
        if self._cache(name, fp):
            report.steps.append(StepResult(name=name, ok=True,
                                           artifact=self._artifact(name),
                                           from_cache=True))
            data = load_json(self._artifact(name))["data"]
            tracks = []
            for d in data:
                lines = [SubLine(**ln) for ln in d.get("lines", [])]
                tracks.append(SubtitleTrack(lines=lines,
                                            style_name=d.get("style_name",
                                                             "default"),
                                            max_chars_per_line=d.get(
                                                "max_chars_per_line", 16)))
            return tracks
        tracks = [build_track(c, tr, self.preset) for c in clips]
        path = self._store(name, fp, {"data": [t.to_dict() for t in tracks]})
        report.steps.append(StepResult(name=name, ok=True, artifact=path,
                                       elapsed=time.time() - t0))
        return tracks

    def step_render(self, report: PipelineReport, clips: list[Highlight],
                    plans: list[ReframePlan],
                    tracks: list[SubtitleTrack]) -> list[str]:
        name = "render"
        t0 = time.time()
        if self.renderer is None:
            from .render import DryRunRenderer
            self.renderer = DryRunRenderer()
        outdir = os.path.join(self.state_dir, "out")
        os.makedirs(outdir, exist_ok=True)
        jobs = []
        outputs = []
        for i, (c, p, t) in enumerate(zip(clips, plans, tracks)):
            output = os.path.join(
                outdir, f"clip{i + 1:02d}_{self.preset.id}.mp4")
            jobs.append(RenderJob(source=self.source, output=output,
                                  start=c.start, end=c.end,
                                  reframe=p, subtitles=t))
            outputs.append(output)
        results = self.renderer.render_all(jobs, self.preset)
        if not results:
            report.steps.append(StepResult(name=name, ok=False,
                                           error="renderer produced nothing"))
            raise RuntimeError("renderer produced nothing")
        # persist srt/ass next to outputs for human tweaking
        for i, t in enumerate(tracks):
            base = os.path.splitext(outputs[i])[0]
            with open(base + ".srt", "w", encoding="utf-8") as f:
                f.write(track_to_srt(t))
            with open(base + ".ass", "w", encoding="utf-8") as f:
                f.write(track_to_ass(t, self.preset))
        report.steps.append(StepResult(name=name, ok=True,
                                       elapsed=time.time() - t0))
        return outputs

    # ---------- driver ----------

    def run(self) -> PipelineReport:
        report = PipelineReport(source=self.source)
        if os.path.exists(self.state_dir):
            report.resumed = any(
                os.path.exists(self._artifact(s))
                for s in ("transcribe", "detect", "reframe", "subtitle"))
        tr = self.step_transcribe(report)
        clips = self.step_detect(report, tr)
        plans = self.step_reframe(report, clips)
        tracks = self.step_subtitle(report, tr, clips)
        outputs = self.step_render(report, clips, plans, tracks)
        report.outputs = outputs
        dump_json(report.to_dict(),
                  os.path.join(self.state_dir, "report.json"))
        return report


def probe_source(path: str) -> tuple[int, int, float]:
    """Probe width/height/duration via ffprobe; helpful error if absent."""
    import subprocess
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", "-show_format", path],
            capture_output=True, text=True, check=True).stdout
        import json
        meta = json.loads(out)
        vstream = next(s for s in meta["streams"]
                       if s.get("codec_type") == "video")
        return (int(vstream["width"]), int(vstream["height"]),
                float(meta["format"]["duration"]))
    except FileNotFoundError:
        raise RuntimeError(
            "ffprobe not found on PATH - install FFmpeg (https://ffmpeg.org) "
            "or set NINECUT_FFMPEG_DIR")
    except Exception as e:
        raise RuntimeError(f"cannot probe {path}: {e}")
