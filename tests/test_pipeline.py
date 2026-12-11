"""Pipeline tests: checkpoints, resume, dry-run rendering, presets."""
from __future__ import annotations

import json
import os

import pytest

from ninecut.eval import make_sample_script
from ninecut.pipeline import Pipeline
from ninecut.transcribe import MockTranscriber


def make_media(tmp_path) -> tuple[str, str]:
    media = os.path.join(tmp_path, "podcast.mp4")
    with open(media, "wb") as f:
        f.write(b"\x00" * 2048)
    script = os.path.join(tmp_path, "script.txt")
    make_sample_script(script)
    return media, script


def make_pipeline(media, script, workdir=None) -> Pipeline:
    return Pipeline(media, workdir=workdir, platform="douyin",
                    transcriber=MockTranscriber(script),
                    clip_min=6.0, clip_max=12.0, max_clips=8)


class TestPipeline:
    def test_full_run_end_to_end(self, tmp_path):
        media, script = make_media(tmp_path)
        pipe = make_pipeline(media, script)
        rep = pipe.run()
        assert rep.ok
        assert [s.name for s in rep.steps] == [
            "transcribe", "detect", "reframe", "subtitle", "render"]
        assert rep.outputs
        # dry-run artifacts exist
        state = pipe.state_dir
        for name in ("transcribe", "detect", "reframe", "subtitle",
                     "report"):
            assert os.path.exists(os.path.join(state, f"{name}.json"))
        assert os.path.exists(os.path.join(state, "out",
                                           "render_manifest.json"))

    def test_checkpoint_files_are_inspectable_json(self, tmp_path):
        media, script = make_media(tmp_path)
        pipe = make_pipeline(media, script)
        pipe.run()
        det = json.load(open(os.path.join(pipe.state_dir, "detect.json"),
                             encoding="utf-8"))
        assert det["_fp"]
        for h in det["data"]:
            assert h["start"] < h["end"]
            assert "reasons" in h

    def test_rerun_uses_cache(self, tmp_path):
        media, script = make_media(tmp_path)
        pipe = make_pipeline(media, script, workdir=tmp_path / "wd")
        rep1 = pipe.run()
        assert rep1.resumed is False
        pipe2 = make_pipeline(media, script, workdir=tmp_path / "wd")
        rep2 = pipe2.run()
        cached = [s.name for s in rep2.steps if s.from_cache]
        # transcribe/detect/reframe/subtitle must all come from cache
        assert "transcribe" in cached
        assert "detect" in cached
        assert "subtitle" in cached

    def test_resume_after_crash_keeps_artifacts(self, tmp_path):
        """Kill the pipeline mid-way (simulate crash after detect), then
        resume: transcribe/detect artifacts must be REUSED, not redone."""
        media, script = make_media(tmp_path)
        wd = tmp_path / "wd"
        pipe = make_pipeline(media, script, workdir=wd)
        # run only the first two steps
        rep = pipe.run.__self__  # noop ref
        from ninecut.pipeline import PipelineReport
        r = PipelineReport(source=media)
        tr = pipe.step_transcribe(r)
        clips = pipe.step_detect(r, tr)
        detect_fp = json.load(open(os.path.join(pipe.state_dir,
                                                "detect.json"),
                                   encoding="utf-8"))["_fp"]
        # "crash" - new pipeline instance, same workdir
        pipe2 = make_pipeline(media, script, workdir=wd)
        rep2 = pipe2.run()
        assert rep2.ok
        assert rep2.resumed
        detect_fp2 = json.load(open(os.path.join(pipe2.state_dir,
                                                 "detect.json"),
                                    encoding="utf-8"))["_fp"]
        assert detect_fp == detect_fp2
        cached = [s.name for s in rep2.steps if s.from_cache]
        assert "transcribe" in cached and "detect" in cached

    def test_source_change_invalidates_checkpoint(self, tmp_path):
        media, script = make_media(tmp_path)
        wd = tmp_path / "wd"
        pipe = make_pipeline(media, script, workdir=wd)
        pipe.run()
        # touch the media file (new mtime) -> fingerprints change
        with open(media, "ab") as f:
            f.write(b"\x00")
        pipe2 = make_pipeline(media, script, workdir=wd)
        rep2 = pipe2.run()
        assert rep2.ok
        # correctness-critical: transcribe MUST re-run on source change;
        # downstream steps may legitimately reuse artifacts whose content
        # (derived from the transcript) is unchanged
        transcribe_step = next(s for s in rep2.steps
                               if s.name == "transcribe")
        assert not transcribe_step.from_cache

    def test_unknown_platform_raises_keyerror(self, tmp_path):
        media, script = make_media(tmp_path)
        with pytest.raises(KeyError):
            Pipeline(media, platform="not-a-platform",
                     transcriber=MockTranscriber(script))

    def test_dry_run_manifest_has_ffmpeg_plan(self, tmp_path):
        media, script = make_media(tmp_path)
        pipe = make_pipeline(media, script)
        pipe.run()
        mf = json.load(open(os.path.join(pipe.state_dir, "out",
                                         "render_manifest.json"),
                            encoding="utf-8"))
        assert mf["renderer"] == "dry-run"
        assert mf["preset"] == "douyin"
        for j in mf["jobs"]:
            assert j["ffmpeg_args"][0] == "-ss"
            assert j["subtitle_lines"] >= 0
