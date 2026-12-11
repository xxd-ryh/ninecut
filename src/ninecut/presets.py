"""Platform presets - one-click aspect/style per target platform."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlatformPreset:
    id: str
    name: str
    width: int
    height: int
    clip_min: float = 20.0        # seconds
    clip_max: float = 60.0
    max_chars_per_line: int = 16  # subtitle
    max_lines: int = 2
    font_size: int = 64
    font_name: str = "Noto Sans CJK SC"
    margin_v: int = 120           # keep clear of platform UI overlays
    notes: str = ""


PRESETS: dict[str, PlatformPreset] = {
    "douyin": PlatformPreset(
        id="douyin", name="抖音", width=1080, height=1920,
        clip_min=15, clip_max=60, max_chars_per_line=13, max_lines=2,
        margin_v=420,  # bottom = engagement bar zone
        notes="字幕避开右侧点赞栏与底部文案区"),
    "xiaohongshu": PlatformPreset(
        id="xiaohongshu", name="小红书", width=1080, height=1440,  # 3:4
        clip_min=15, clip_max=90, max_chars_per_line=16, max_lines=2,
        margin_v=200,
        notes="3:4 也接受 9:16；字幕居中偏下"),
    "bilibili": PlatformPreset(
        id="bilibili", name="B站", width=1080, height=1920,
        clip_min=30, clip_max=120, max_chars_per_line=18, max_lines=2,
        margin_v=260,
        notes="动态/竖屏分区；字幕可稍长"),
    "shipinhao": PlatformPreset(
        id="shipinhao", name="视频号", width=1080, height=1260,  # 6:7
        clip_min=15, clip_max=60, max_chars_per_line=15, max_lines=2,
        margin_v=180,
        notes="6:7 原生竖屏；字幕避开底部标题"),
    "shorts": PlatformPreset(
        id="shorts", name="YouTube Shorts", width=1080, height=1920,
        clip_min=15, clip_max=60, max_chars_per_line=20, max_lines=2,
        font_name="Arial",
        margin_v=380,
        notes="9:16；字幕避开标题与评论浮层"),
    "reels": PlatformPreset(
        id="reels", name="Instagram Reels", width=1080, height=1920,
        clip_min=15, clip_max=90, max_chars_per_line=20, max_lines=2,
        font_name="Arial",
        margin_v=420,
        notes="9:16；字幕避开右下操作区"),
}


def get_preset(platform: str) -> PlatformPreset:
    if platform not in PRESETS:
        raise KeyError(
            f"unknown platform '{platform}'; available: {', '.join(PRESETS)}")
    return PRESETS[platform]
