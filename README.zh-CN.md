# talkinghead-mac

**在 Apple 芯片的 Mac 上本地生成数字人口播视频，免费、离线。** 输入一张照片（或一段几秒的短片）和一段语音，输出对好口型的 mp4。M1 Ultra 上，1 分钟的成片约 73 秒渲染完。

[English](README.md) · [基准与评分](docs/benchmarks.zh-CN.md) · [给 Agent 和维护者](AGENTS.md)

本项目是 [Ampixa talkinghead](https://github.com/Ampixa/talkinghead)（Apache-2.0，由 [Ditto](https://github.com/antgroup/ditto-talkinghead) 蒸馏而来）之上的一层薄封装。模型是他们的。这个仓库补上了我们在 Mac Studio 上把它用于日常生产时缺的几样东西：

| 内容 | 为什么需要 |
| --- | --- |
| **按机器选择 Core ML 计算单元**（`thmac/units.py`） | 上游固定用 `ComputeUnit.ALL` 运行变形网络。在 M1 Ultra 上每帧要 460 毫秒；换成 `CPU_AND_GPU` 只要 24 毫秒，输出相同（最大差 0.00024）。程序在每台机器上实测一次并缓存结果，`ALL` 本来就快的芯片不受影响。 |
| **渲染封装**（`thmac/render.py`、`bin/talkinghead.sh`） | 任意帧率的视频源、渲染排队锁、成片校验通过后才落到正式文件名、把上游的警告作为数据返回。 |
| **MCP 服务**（`thmac/mcp_server.py`） | 给 Claude Code、Codex 等 Agent 用的 `avatar_video`、`avatar_status`、`doctor`。后台任务、服务端等待、结果缓存。 |
| **口型核对工具**（`thmac/lipcheck.py`） | 逐帧嘴部开合对比语音轨，并能出图。我们靠它淘汰了另外两个模型。 |
| **实测数据**（[docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md)） | 中文语音下的速度、内存和口型核对结果，包括被淘汰的方案。 |

## M1 Ultra 实测（64 GB，macOS 15.8）

| 输入 | 成片时长 | 渲染用时 | 峰值内存 |
| --- | --- | --- | --- |
| 照片，`--quality fast` | 12.4 秒 | 21 秒 | 1.7 GB |
| 照片，`--quality fast` | 61.7 秒 | 73 秒 | 2.5 GB |
| 照片，`--quality full` | 61.7 秒 | 239 秒 | 3.8 GB |
| 3 秒短片，`--quality fast` | 12.4 秒 | 33 秒 | 2.6 GB |
| 同一张照片，用上游默认的计算单元 | 12.4 秒 | 162 秒 | 2.5 GB |

用时是整个进程的墙钟时间，含模型加载。输出为 25 帧/秒，尺寸与输入相同。

## 安装

需要 Apple 芯片、macOS 14 及以上、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 git。

```sh
git clone https://github.com/6667084/talkinghead-mac.git
cd talkinghead-mac
./install.sh            # 加 --full 可安装更清晰的 PyTorch 渲染器（多占约 400 MB）
```

所有东西都装在这个文件夹里：固定版本的上游源码、一个 Python 3.11 环境、约 590 MB 的模型文件（从 Hugging Face 下载，并按上游的 SHA-256 清单逐个校验，清单本身的摘要固定写在 `install.sh` 里）。不往系统里装任何东西。装完之后渲染不需要联网。

安装脚本先从 Ampixa 获取源码和权重，任何一个拿不到时改用我们保存的副本：保留了固定提交的 [fork](https://github.com/6667084/talkinghead)，以及 Hugging Face 上的原样[权重镜像](https://huggingface.co/YCF-AI/talkinghead-mac)。`./install.sh --mirror` 只用副本。两者都按同一个提交哈希和同一组固定摘要校验（清单、每个权重文件、`LICENSE`、`NOTICE`），摘要没覆盖到的文件会被删掉，所以副本装不进不同的内容。

国内网络可先设置 `HF_ENDPOINT=https://hf-mirror.com`。如果终端里设了 SOCKS 代理（`ALL_PROXY=socks5h://…`），脚本会自动忽略它，因为 `huggingface_hub` 缺少 `socksio` 时会直接报错；HTTP 代理照常生效。

## 使用

```sh
bin/talkinghead.sh 照片.jpg 语音.wav 成片.mp4
bin/talkinghead.sh 短片.mp4 语音.mp3 成片.mp4 --quality full
bin/talkinghead.sh 照片.jpg 语音.wav 成片.mp4 --head-motion 1.4 --gestures --emotion happy
bin/talkinghead.sh --bench                               # 本机各计算单元的速度表
bin/talkinghead.sh --lipcheck 语音.wav 成片.mp4 --plot 曲线.png
```

**照片模式。** 用正脸、**闭嘴**、光线均匀的照片。脸会说话、眨眼、轻微转头，身体不动。张着嘴的照片会让嘴始终合不上（基准里有实测），程序发现时会返回警告。

**短片模式。** 把照片换成一段短片，几秒就够。短片会正放再倒放来铺满语音时长，所以原片的上半身、手和头部动作都保留，只重做嘴和表情。口型比照片模式弱，原片里的人没在说话时效果最好。上游把这个模式标为实验性。

**它做不到的事。** 它不会按语音生成新的手势或身体动作。要那种效果得用整帧的视频扩散模型，我们在同一台机器上实测，那类模型每生成 1 分钟视频约需 7 小时。

## MCP 服务

```sh
uv --directory /path/to/talkinghead-mac run python -m thmac.mcp_server
```

Claude Code：`claude mcp add media-avatar -- uv --directory /path/to/talkinghead-mac run python -m thmac.mcp_server`

| 工具 | 作用 |
| --- | --- |
| `avatar_video(source, audio, job, name, quality, emotion, head_motion, gestures, seed, wait_s)` | 渲染到 `<job>/avatar/<name>.<指纹>.mp4`。最多等 `wait_s` 秒，返回 `completed` 或 `job_id`。输入和参数相同时直接返回已有成片。 |
| `avatar_status(job_id, wait_s)` | 在服务端等待后台任务。 |
| `doctor()` | 检查环境、权重、计算单元选择和磁盘空间。不渲染、不联网。 |

`job` 必须是绝对路径，且不能在临时或缓存目录里，避免成片被系统清掉。

## 口型到底怎么样？

![三种渲染方式的嘴部开合与语音响度](docs/lipcheck.png)

同一句 12 秒的普通话，三种做法。灰色竖带是停顿，底部短线是 b/p/m 的起点，也就是双唇应该闭合的位置。用闭嘴照片的照片模式，每个双唇音都闭合，后半段的停顿也闭合，但前三处停顿留了一条缝。短片模式跟语音跟得没那么紧。张嘴的照片则始终合不上。

这些是合理性核对，不是 SyncNet 评分；上游也只评测过英语和尼泊尔语。正式使用前，请用你自己的说话人渲染一段看一看。图背后的数字、被淘汰的模型，详见 [docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md)。

## 已知限制

- 脸部比原照片略软。`--quality full` 在牙齿和边缘处更清晰。
- 只用一位男声、一张脸、普通话测过。女声、戴眼镜、侧脸和其他语言在这里没有测。
- `--emotion happy` 会一直保持微笑，停顿时嘴不闭。
- 短片模式会把源视频的每一帧都载入：一段 16 秒、60 帧的源片峰值内存 5.1 GB。长片请先裁短。
- 同一时间只跑一个渲染，其余的在文件锁上排队。

## 许可与致谢

本仓库的代码采用 Apache-2.0。仓库里不含模型权重，也不含上游代码；`install.sh` 会下载什么、各自是什么许可，见 [NOTICE](NOTICE)。模型的全部功劳属于 [Ampixa](https://github.com/Ampixa/talkinghead) 以及 Ditto、LivePortrait、MediaPipe 的作者。

只用你本人的、或已获授权的肖像和声音；在平台或法律要求的场合，请标明视频为合成内容。
