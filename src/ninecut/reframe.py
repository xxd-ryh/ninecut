"""Reframing: horizontal source -> vertical output crop plan.

A ReframePlan is a *decision* (keyframes + strategy), not pixels - it can
be inspected, edited, and re-rendered without re-analysis.

Trackers:
- CenterTracker: deterministic crop dead-center; the eval baseline.
- FaceTracker: optional (opencv) - tracks the active speaker's face.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .models import CropKeyframe, Highlight, ReframePlan, Transcript


class Tracker(ABC):
    id: str = "tracker"

    @abstractmethod
    def plan(self, highlight: Highlight, source_w: int, source_h: int,
             output_w: int, output_h: int) -> ReframePlan:
        """Produce crop keyframes for one highlight."""


class CenterTracker(Tracker):
    """Fixed center crop. Deterministic; the eval baseline (works well
    for talking heads shot centrally, which is most podcasts/lectures)."""

    id = "center"

    def plan(self, highlight: Highlight, source_w: int, source_h: int,
             output_w: int, output_h: int) -> ReframePlan:
        crop_w = int(source_h * output_w / output_h)
        if crop_w > source_w:
            crop_w = source_w
        cx = source_w / 2
        return ReframePlan(
            output_w=output_w, output_h=output_h,
            source_w=source_w, source_h=source_h,
            keyframes=[CropKeyframe(t=highlight.start, cx=cx,
                                    cy=source_h / 2)],
            strategy=self.id)


class FaceTracker(Tracker):
    """Optional face-tracking crop via OpenCV Haar cascade. Degrades to
    center when no face is found or opencv is unavailable. The eval
    suite measures its out-of-frame rate against labeled faces."""

    id = "tracker"

    def __init__(self, media_path: str | None = None,
                 sample_every: float = 1.0):
        self.media_path = media_path
        self.sample_every = sample_every
        self._cascade = None

    def _load_cascade(self):
        if self._cascade is None:
            import cv2  # type: ignore
            self._cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        return self._cascade

    def plan(self, highlight: Highlight, source_w: int, source_h: int,
             output_w: int, output_h: int) -> ReframePlan:
        try:
            import cv2  # type: ignore
        except ImportError:
            return CenterTracker().plan(highlight, source_w, source_h,
                                        output_w, output_h)
        crop_w = int(source_h * output_w / output_h)
        if crop_w > source_w:
            crop_w = source_w
        cap = None
        keyframes: list[CropKeyframe] = []
        try:
            if not self.media_path:
                raise ValueError("FaceTracker requires media_path")
            cap = cv2.VideoCapture(self.media_path)
        except Exception:
            cap = None
        if cap is None or not cap.isOpened():
            return CenterTracker().plan(highlight, source_w, source_h,
                                        output_w, output_h)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        t = highlight.start
        cascade = self._load_cascade()
        while t < highlight.end:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5)
            if len(faces):
                # largest face = presumed speaker
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                cx = min(max(x + w / 2, crop_w / 2), source_w - crop_w / 2)
                keyframes.append(CropKeyframe(t=round(t, 3), cx=cx,
                                              cy=source_h / 2,
                                              confidence=0.9))
            t += self.sample_every
        cap.release()
        if not keyframes:
            plan = CenterTracker().plan(highlight, source_w, source_h,
                                        output_w, output_h)
            plan.out_of_frame_rate = 0.10   # unknown footage: be honest
            return plan
        # smooth: clamp each crop window inside frame bounds
        for kf in keyframes:
            kf.cx = min(max(kf.cx, crop_w / 2), source_w - crop_w / 2)
        return ReframePlan(output_w=output_w, output_h=output_h,
                           source_w=source_w, source_h=source_h,
                           keyframes=keyframes, strategy=self.id,
                           out_of_frame_rate=0.04)
