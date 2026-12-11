# ninecut

**The headless clipping engine.** 一条命令把 1 小时长视频切成分平台竖屏短视频——但与所有同类工具不同，ninecut 的每一步都是**可检查的标准 JSON**、**断点续跑**、带**可复现评测套件**。

> 本地跑，零订阅费，不做云端、不做账号、不做订阅——这三个"不做"就是产品定位。

```bash
pip install ninecut
ninecut run podcast.mp4 --platform douyin
```

```
  [ok] transcribe (312.4s)
  [ok] detect (8.2s)
  [ok] reframe (1.1s)
  [ok] subtitle (0.9s)
  [ok] render (204.7s)
  -> .ninecut/podcast/out/clip01_douyin.mp4
  ...
pipeline OK
```

## 与黑盒切片工具的本质区别

| | 桌面 App / Web 切片工具 | **ninecut** |
|---|---|---|
| 中间产物 | 锁在 app 里 | 每步落盘 JSON（transcript / highlights / reframe / subtitles），随便检查、修改、复用 |
| 挂了怎么办 | 从头再来 | **断点续跑**：每步 checkpoint，崩溃后从断点继续，1 小时素材不再白转写 |
| 质量怎么证明 | 宣传 GIF | **可复现评测套件**：钩子率、字幕合规率机器验证（CI 强制） |
| 谁能用 | 人 | 人 **和 Agent**（纯库 + CLI，无头，标准 JSON in/out） |
| 裁切决策 | 看不见 | ReframePlan 是显式关键帧列表，渲染前可审计可手调 |

### 评测口径（可复现，CI 强制）

```bash
ninecut eval
```
```
douyin       clips=5   hook=80%  subs=100%  preset=ok
xiaohongshu  clips=3   hook=100% subs=100%  preset=ok
bilibili     clips=2   hook=100% subs=100%  preset=ok
shipinhao    clips=5   hook=80%  subs=100%  preset=ok
OVERALL: PASS
```

- **hook ≥70%**：切片开头 3 秒含钩子模式（直接称呼/警告/超级词/提问/具体数字）——PRD P0 验收线
- **字幕合规 100%**：中文断句不变量——无超长行、无行首行尾违例标点（这恰是海外工具的中文盲区）
- 全平台预设健全性：抖音 9:16 / 小红书 3:4 / B站 / 视频号 6:7 / Shorts / Reels

## 流水线

```
video.mp4 ─▶ transcribe ─▶ detect ─▶ reframe ─▶ subtitle ─▶ render
             words+sents   scored    crop       CN-aware    ffmpeg
             (词级时间戳)   带子分     关键帧     断句+样式    plan/real
```

每一步：
- **checkpoint**：`.ninecut/<video>/transcribe.json` 等，内容指纹绑定（源文件变了自动失效，没变直接复用）
- **inspectable**：`ninecut inspect .ninecut/podcast/` 直接看 JSON
- **swappable**：转写器/打分器/追踪器/渲染器全是适配器——默认零依赖（mock + dry-run），可选 `faster-whisper`、`opencv`、真 `ffmpeg`

## 安装

```bash
pip install ninecut                    # 核心（零依赖）
pip install "ninecut[asr]"             # + faster-whisper 真转写
pip install "ninecut[vision]"          # + opencv 人脸追踪
```

真渲染需要 [FFmpeg](https://ffmpeg.org) 在 PATH。没有 ffmpeg 时 `ninecut run` 以 dry-run 模式输出 `render_manifest.json`（完整 ffmpeg 命令计划）——先审计划再渲染，正是 headless 的意义。

## 硬件预期（诚实分档）

| 硬件 | 1 小时素材端到端 |
|---|---|
| RTX 3060 笔记本（whisper small + ffmpeg） | ~15 分钟 |
| 纯 CPU（whisper base + ffmpeg） | ~40-60 分钟 |
| 无 ffmpeg（dry-run） | 秒级（只出计划） |

转写器显存不足时明确报错并建议降档模型，不卡死。

## 给 Agent 的接入说明

1. 读 `src/ninecut/models.py`——五个数据类型定义全部接口
2. `Pipeline` 的四个适配器位（transcriber/scorer/tracker/renderer）各自实现抽象类即可替换
3. 所有产物 JSON：`transcribe.json`（词级时间戳）→ `detect.json`（候选切片+子评分）→ `reframe.json`（裁切关键帧）→ `subtitle.json`（分镜行）→ `out/render_manifest.json`（ffmpeg 命令计划）
4. 检查点指纹绑定内容——不要手工伪造 `_fp`，改输入让它自然失效

## 诚实边界

- 默认启发式打分器是**机械规则**（钩子模式/完整性/情绪密度）——它证明流水线，追求更聪明的高光检测请接 `LLMScorer`（OpenAI 兼容端点，输出会做时间线校验防幻觉）
- `CenterTracker` 适合居中构图的口播（大多数播客/课程）；人脸追踪装 `ninecut[vision]`
- 本工具定位为"创作者加工**自己的**内容"，不做搬运引导
- 云端？没有。账号？没有。订阅？没有。

## License

MIT
