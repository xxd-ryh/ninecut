# Installing ninecut

## For humans

```bash
# core: pipeline with mock transcriber + dry-run renderer (zero deps)
pip install ninecut

# real transcription (faster-whisper)
pip install "ninecut[asr]"

# face-tracked reframing (opencv)
pip install "ninecut[vision]"
```

For real rendering, install FFmpeg and put it on PATH
(https://ffmpeg.org/download.html). Without ffmpeg, `ninecut run` still
works in dry-run mode and writes the full ffmpeg command plan.

```bash
ninecut run podcast.mp4 --platform douyin --hotwords "RLHF,LoRA"
ninecut inspect .ninecut/podcast/     # read every checkpoint JSON
ninecut eval                          # reproducible quality suite
```

## For agents

ninecut is headless by design - an agent can drive the whole pipeline:

1. **Data contract**: `src/ninecut/models.py` defines Transcript,
   Highlight, ReframePlan, SubtitleTrack, RenderJob. All JSON round-trip.
2. **Run**: `ninecut run <media> --platform <id> --out <workdir>` (or
   import `Pipeline` and pass adapters).
3. **Inspect**: every step writes `<step>.json` with a `_fp` content
   fingerprint into the workdir. Read `detect.json` to see candidate clips
   with per-dimension subscores (hook/complete/emotion/density).
4. **Edit any artifact**: e.g. drop a bad clip from `detect.json`'s
   downstream by deleting the file and re-running after edit - the
   fingerprint contract keeps everything consistent.
5. **Verify**: `ninecut eval` must print OVERALL: PASS; `pytest` for unit
   coverage.

Never bypass checkpoints by hand-editing `_fp` - change the input instead.
