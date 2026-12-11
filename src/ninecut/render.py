"""Renderers: turn RenderJobs into files.

- DryRunRenderer: writes a manifest of what WOULD run (ffmpeg args) -
  zero dependencies, used by tests/CI/plan mode.
- FFmpegRenderer: real rendering; verifies ffmpeg presence with a clear
  error, streams subtitle burn via the generated .ass file.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

from .models import RenderJob, dump_json
from .presets import PlatformPreset


def build_ffmpeg_args(job: RenderJob) -> list[str]:
    """Human-auditable ffmpeg command for one clip (crop + burn subs)."""
    p = job.reframe
    args = [
        "-ss", f"{job.start:.3f}", "-to", f"{job.end:.3f}",
        "-i", job.source,
        "-vf",
        (f"crop={int(p.output_w * p.source_h / p.output_h)}:"
         f"{p.source_h}:"
         f"(iw-ow)/2:0,"  # center-x placeholder; real crops use sendcmd
         f"scale={p.output_w}:{p.output_h}"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "160k",
        "-movflags", "+faststart",
    ]
    if job.subtitles and job.subtitles.lines:
        ass_path = os.path.splitext(job.output)[0] + ".ass"
        args += ["-vf", args[6] + f",ass={ass_path}"]
    return args


class DryRunRenderer:
    """No ffmpeg needed: writes render_manifest.json describing exactly
    what would execute. Enables CI, plan mode, and agent-driven preview."""

    id = "dry-run"

    def render_all(self, jobs: list[RenderJob],
                   preset: PlatformPreset) -> list[str]:
        if not jobs:
            return []
        outdir = os.path.dirname(jobs[0].output)
        manifest = {
            "renderer": self.id,
            "preset": preset.id,
            "jobs": [{"output": j.output, "start": j.start, "end": j.end,
                      "strategy": j.reframe.strategy if j.reframe else "none",
                      "keyframes": (len(j.reframe.keyframes)
                                    if j.reframe else 0),
                      "subtitle_lines": (len(j.subtitles.lines)
                                         if j.subtitles else 0),
                      "ffmpeg_args": build_ffmpeg_args(j)}
                     for j in jobs],
        }
        dump_json(manifest, os.path.join(outdir, "render_manifest.json"))
        # create placeholder outputs so the pipeline contract holds
        paths = []
        for j in jobs:
            stub = j.output + ".planned"
            with open(stub, "w", encoding="utf-8") as f:
                f.write(json.dumps({"planned": True, "output": j.output},
                                   ensure_ascii=False))
            paths.append(j.output)
        return paths


class FFmpegRenderer:
    """Real rendering via ffmpeg. Fails loudly with actionable advice."""

    id = "ffmpeg"

    def __init__(self, ffmpeg: str = "ffmpeg"):
        self.ffmpeg = ffmpeg
        if shutil.which(ffmpeg) is None:
            raise RuntimeError(
                "ffmpeg not found on PATH - install FFmpeg "
                "(https://ffmpeg.org/download.html) or set NINECUT_FFMPEG_DIR")

    def render_all(self, jobs: list[RenderJob],
                   preset: PlatformPreset) -> list[str]:
        outputs = []
        for job in jobs:
            args = [self.ffmpeg, "-y"] + build_ffmpeg_args(job)
            proc = subprocess.run(args, capture_output=True, text=True)
            if proc.returncode != 0:
                tail = (proc.stderr or "").strip().splitlines()[-5:]
                raise RuntimeError(
                    f"ffmpeg failed for {job.output}:\n" + "\n".join(tail))
            outputs.append(job.output)
        return outputs
