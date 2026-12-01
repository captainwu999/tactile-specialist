# Specialist 中文教程：上传视频后转换数据与 MuJoCo 回放

本文用于在 **tiger5090 的 `/home/zilu/tactile-specialist`** 处理 Insta360 X3 原始录像。登录账户是 `tiger`，项目目录位于 `/home/zilu`；这两个名字不同是正常的。

流程：**原始 INSV → base（同步录像、IMU）→ estimate / viz（轨迹、关节）→ state（训练状态）→ MuJoCo 回放或 MP4**。Rerun 用于检查原始图像和估计结果，MuJoCo 用于查看夹爪模型的运动。

本文基于上游 `da29719`，新增了 `scripts/replay.py`。没有真实录像时，环境测试和合成数据演示不能证明你的录像一定能处理成功。最终还需用第一组真实数据验收。

## 1. 已上传的视频需要满足什么条件

每台 X3 的一次录像需要成对的原始文件，例如：

```text
VID_20261118_150000_00_001.insv
VID_20261118_150000_10_001.insv
```

- 保留原文件名；不要改成 `left.insv`。程序使用文件名里的日期时间和相机序列号生成 session ID。
- 同一台相机的两个文件放在同一目录。不同相机分开存，避免同名覆盖。
- 两台相机要录到同一次操作，且录制时间有重叠；一次转换只传入每台相机的一个 `_00_` 文件。
- 保留原始音频、IMU 和相机标定元数据。App/Studio 导出的普通 MP4、拼接视频、LRV 预览文件不能替代原始 INSV。
- 输入检查要求单镜头画面为正方形，并存在 `_10_` 配对文件。
- 长录像产生多个分段时，不要把不同分段当成不同相机传入，也不要直接拼接二进制文件。本教程先处理一组完整配对录像。

**录像建议与项目要求不同：**X3 建议使用全景普通录像、5.7K/30 fps。5.7K 能产生本流程需要的两个镜头文件；30 fps 和普通录像是起始建议，项目没有硬编码必须采用这一组模式。参考 [X3 文件格式](https://onlinemanual.insta360.com/x3/en-us/operating-tutorials/storage/fileformat)。

### 1.1 不只是有视频就能生成操作数据

轨迹和手指角度恢复还依赖以下实物条件：

| 条件 | 本地代码的要求 |
|---|---|
| AprilTag 标记族 | `tagStandard41h12`，不是任意 AprilTag 或二维码 |
| 固定锚点 | 墙壁/天花板上的静止标记，已知 ID 和实际边长 |
| 夹爪模型 | 默认 `specialist_handheld`，实际几何与标签位置应符合模型 |
| 夹爪标签 | 夹爪基座与两根手指上的标签需有足够清晰的观测 |
| 标记尺寸 | 代码默认锚点 `0.1 m`、夹爪标签 `0.01 m`，按实物设置 |

边长是检测器四个标记角点之间对应的物理边长，不能把打印纸边距算进去。尺寸错误会影响恢复轨迹的尺度。模型来自 [specialist_description](https://github.com/specialist-ai/specialist_description)，包含 URDF、MJCF 和网格资源。

### 1.2 state 阶段需要起止手势

这些是当前 `state.py` 的实际判定规则，不是可忽略的录制建议：

- 开始时，每个夹爪在锚点附近低速停留。算法选取低速时离任一锚点最近的位置，并扩展为连续低速段；速度阈值为 `0.15 m/s`，持续至少 `0.4 s`，结束点不晚于录制 IMU 时间跨度的前 `10%`。
- 结束时，需要所有相机 IMU 都检测到的一组明显加速度尖峰。算法选出的最强共同敲击事件必须在录制跨度的最后 `10%`。
- 默认在开始停留结束后、结束敲击前各留出 `1 s` 安全边界，即 `--margin 1`。
- 声音拍手用于两机音频同步；末尾敲击需要让相机 IMU 检测到运动。这是两件不同的事，不要敲击镜头。

没有这些手势，可能仍能生成 base 和 estimate，但 state 会失败。当前 `state.py` 没有 `--start` / `--end` 手动时间窗口选项，调小 margin 不能绕过手势检测。

## 2. 登录并进入工作环境

以下处理命令均在 **tiger5090** 执行；登录命令在你当前电脑执行：

```bash
ssh tiger5090
```

进入服务器后，每次新开终端先运行：

```bash
cd /home/zilu/tactile-specialist
export PATH="/home/tiger/.local/bin:$PATH"
set -o pipefail
nvidia-smi
uv run --no-sync python --version
```

`--no-sync` 使用已安装环境，避免日常处理时意外更新依赖。`pipefail` 让后续 `tee` 保存日志时仍能反映处理脚本的失败。

首次安装/环境重建方法见文末。已经配置完成的机器无需每次重新安装。

## 3. 整理一次录像并填写参数

推荐目录：

```text
/home/zilu/tactile-specialist/data/
├── raw/pick_cup/take_001/
│   ├── camera_a/  # 第一台相机的 00、10 原始文件
│   └── camera_b/  # 第二台相机的 00、10 原始文件
├── processed/pick_cup/  # 同一任务的多个 session
└── run_logs/
```

下面是示例参数。**替换两条视频路径及真实锚点信息，不要照抄示例文件名和 ID。**

```bash
TASK=pick_cup
TAKE=take_001
RAW="$PWD/data/raw/$TASK/$TAKE"
OUT="$PWD/data/processed/$TASK"
RUN_LOG="$PWD/data/run_logs/${TASK}_${TAKE}"
mkdir -p "$OUT" "$RUN_LOG"

CAM_A="$RAW/camera_a/VID_20261118_150000_00_001.insv"
CAM_B="$RAW/camera_b/VID_20261118_150003_00_001.insv"
ANCHOR_ID=0                 # 改为实物锚点 ID
ANCHOR_SIZE=0.10            # 米，改为实测值
GRIPPER_TAG_SIZE=0.01       # 米，改为实测值
export CAM_A CAM_B
```

可以先列出已上传文件，再填写变量：

```bash
find "$RAW" -type f -name '*.insv' -printf '%P\n' | sort
```

### 3.1 检查文件配对、时长及 IMU

```bash
uv run --no-sync python - <<'PY'
import os
from pathlib import Path
import numpy as np
from specialist.loader.capture import probe_capture
from specialist.loader.parse_insv import load_insv

serials = []
for key in ('CAM_A', 'CAM_B'):
    path = Path(os.environ[key])
    cap = probe_capture(path)
    insv = load_insv(path)
    serial = str(insv.capture.get('serial_number', ''))
    assert serial and serial not in serials, '相机序列号缺失或重复'
    serials.append(serial)
    assert cap.duration > 0 and cap.fps > 0, '视频时长/帧率异常'
    assert len(insv.imu_timestamps) > 1, 'IMU 数据不足'
    assert np.isfinite(insv.gyro).all() and np.isfinite(insv.accel).all()
    print(key, path.name, 'rear=', cap.rear_path.name)
    print('serial=', serial, 'fps=', cap.fps, 'duration=', cap.duration,
          'imu_samples=', len(insv.imu_timestamps))
PY
```

通过这一步代表视频配对与关键元数据能读取，不代表音频匹配或轨迹恢复已经通过。单机时将循环改为 `('CAM_A',)`。

## 4. 转换并对齐两台相机

```bash
uv run --no-sync python scripts/convert.py \
  --input-insvs "$CAM_A" "$CAM_B" \
  --output-dir "$OUT" 2>&1 | tee "$RUN_LOG/01_convert.log"
```

程序自动读取每台相机的 `_10_` 文件，以第一条输入的时钟为基准，根据音频包络互相关计算另一台的时间偏移，同时平移视频、IMU 和曝光时间戳，并截取共同覆盖区间。

重点检查日志：

- `audio sync: ... offset=... peak_ratio=...`：偏移和匹配可信度。搜索范围为 ±30 秒，峰值比最低为 1.3；低于阈值会报歧义错误。通过阈值也应结合录像检查是否误匹配。
- `session window: [起点, 终点] s`：应为有意义的正时长。
- `Wrote .../base/<session-id>.rrd`：转换成功产物。

这里是软件时间对齐，不是硬件曝光同步；当前仅估计固定偏移，不校正长录像的时钟漂移。相机输入顺序也不等于左右手顺序。

**从最后的 Wrote 输出复制真实路径，设置后续变量：**

```bash
BASE="$OUT/base/实际的session-id.rrd"   # 替换文件名
test -f "$BASE"
SESSION_ID="$(basename "$BASE" .rrd)"
ESTIMATE="$OUT/estimate/$SESSION_ID.rrd"
STATE="$OUT/state_s8_r100/$SESSION_ID.rrd"
```

单机命令只传一条 `_00_`：

```bash
uv run --no-sync python scripts/convert.py \
  --input-insvs "$CAM_A" --output-dir "$OUT"
```

仅检查转换是否可用时可加 `--duration 20 --output-dir data/processed/smoke_test`。这会截断 session，常常丢失结束手势，**不能据此要求后面的 state 一定成功**。正式数据使用完整录像及独立输出目录。

## 5. 恢复轨迹和手指角度

先定位随项目安装的模型：

```bash
URDF="$(uv run --no-sync python -c 'from specialist_description import get_urdf_path; print(get_urdf_path("specialist_handheld"))')"
export URDF
test -f "$URDF"
```

执行：

```bash
uv run --no-sync python scripts/estimate.py \
  --base "$BASE" \
  --anchor.tag-ids "$ANCHOR_ID" \
  --anchor.tag-size "$ANCHOR_SIZE" \
  --gripper.tag-size "$GRIPPER_TAG_SIZE" \
  --urdf-path "$URDF" \
  --output-dir "$OUT" 2>&1 | tee "$RUN_LOG/02_estimate.log"
```

多个固定锚点可写 `--anchor.tag-ids 0 1 2`，第一个定义世界坐标参考；ID 必须来自实物。夹爪基座和手指标签由程序结合后镜头及 URDF 自动发现，不在锚点参数里填写。

预期输出：

```text
estimate/<session-id>.rrd
viz/<session-id>.rrd
assets/gripper-<URDF哈希前12位>.rrd
blueprints/specialist.rbl
```

检查日志中的标签发现、锚点观测和优化结果。双机互见标签提供交叉约束，但观测数量本身不是质量保证。首次运行 GPU 光流会进行编译/预热，可能比后续慢；不要把这个阶段误认为程序卡死。

## 6. 用 Rerun 检查估计结果

获取这次模型对应的资产路径：

```bash
MODEL_HASH="$(uv run --no-sync python -c 'import hashlib, os; from pathlib import Path; print(hashlib.sha256(Path(os.environ["URDF"]).read_bytes()).hexdigest()[:12])')"
ASSET="$OUT/assets/gripper-$MODEL_HASH.rrd"
```

在有图形桌面的 tiger5090 终端运行：

```bash
uv run --no-sync rerun "$OUT/blueprints/specialist.rbl" \
  "$BASE" "$ESTIMATE" "$OUT/viz/$SESSION_ID.rrd" \
  --asset "$ASSET"
```

普通 SSH 没有桌面时，可以在你当前电脑把整个任务输出目录下载回来，用匹配版本的 Rerun 打开；目录完整保留可以避免漏掉模型资产。示例在当前电脑执行：

```bash
mkdir -p "$HOME/specialist_results"
rsync -av --progress tiger5090:/home/zilu/tactile-specialist/data/processed/pick_cup/ \
  "$HOME/specialist_results/pick_cup/"
```

检查：轨迹是否有不合理跳变、手指开合是否跟视频对应、标记重投影是否贴合图像、双机的相对位置和尺度是否合理。结果异常先回到标记、尺寸、模型和同步检查，不要直接当训练数据使用。

## 7. 生成 state 数据

```bash
uv run --no-sync python scripts/state.py \
  --base "$BASE" --estimate "$ESTIMATE" \
  --urdf-path "$URDF" --output-dir "$OUT" \
  --scale 8 --f-row 100 --margin 1 \
  2>&1 | tee "$RUN_LOG/03_state.log"
```

默认输出为 `$OUT/state_s8_r100/$SESSION_ID.rrd`：

| 内容 | 含义 |
|---|---|
| `state/left`、`state/right` | 左右手数据；单机默认右手 |
| 图像 | 后镜头按块平均缩小；原图 2880×2880 时 scale=8 得到 360×360 |
| 位姿 | 夹爪基座标签在世界坐标系中的位置和朝向 |
| 线速度/角速度 | 世界坐标系，单位 m/s、rad/s |
| opening | 耦合手指角度，单位 rad，左指取正向、右指相反 |
| row | 默认每秒 100 个状态行；图像仍按录像帧率采样，并非 100 fps |

检查 Wrote、有效时间窗口、左右手判定、图像数量与状态行范围。换 URDF 后不能直接沿用旧 estimate，程序会检查模型 SHA256。双手对应关系由轨迹判断，不由 camera_a / camera_b 文件夹名决定。

## 8. 用 MuJoCo 看操作回放

新增入口 `scripts/replay.py` 读取 **state 层**，使用同一 `specialist_description` 包的 handheld MJCF。它按原时间线回放夹爪位姿和手指开合，支持单手/双手。

这是运动学回放：每帧设置姿态和关节角，再运行正向运动学；没有执行接触动力学、训练策略或机械臂逆解。画面中的地面是参考平面，不是从视频重建的桌面。被抓物体和人体也不会凭空出现在仿真里。

### 8.1 有桌面：打开交互窗口

在 tiger5090 本机桌面或远程桌面的终端运行：

```bash
cd /home/zilu/tactile-specialist
export PATH="/home/tiger/.local/bin:$PATH"
STATE="/home/zilu/tactile-specialist/data/processed/pick_cup/state_s8_r100/实际的session-id.rrd"
uv run --no-sync python scripts/replay.py --state "$STATE"
```

支持鼠标操作 MuJoCo 视角。`--speed 0.5` 半速，`--speed 2` 双倍速度；窗口模式可用 `--loop` 循环播放。普通 SSH 没有 DISPLAY 时，请使用下面的 MP4 导出方式。

### 8.2 无桌面：导出 MP4

```bash
mkdir -p "$OUT/replay"
MUJOCO_GL=egl uv run --no-sync python scripts/replay.py \
  --state "$STATE" \
  --output "$OUT/replay/$SESSION_ID.mp4" \
  --fps 30 --width 1280 --height 720 \
  2>&1 | tee "$RUN_LOG/04_replay.log"
```

视频按状态的真实时间播放，渲染帧之间的位置和开合使用线性插值，朝向使用四元数球面插值。已有 MP4 默认拒绝覆盖，确认后可加 `--overwrite`。

在当前电脑下载导出的视频：

```bash
rsync -av --progress tiger5090:/home/zilu/tactile-specialist/data/processed/pick_cup/replay/ \
  "$HOME/specialist_results/pick_cup/replay/"
```

默认回放检查 state 中的 URDF 哈希是否与当前模型一致。使用自定义夹爪时，需要同时提供匹配的 `--urdf-path` 和 `--mjcf-path`；两者必须描述同一几何和关节，具备 `base`、`base_tag`、`left_finger`、`right_finger` 命名。只更换模型文件来“看起来差不多”可能导致回放错误。

## 9. 可选：注册到 Rerun catalog

没有 catalog 服务时跳过本节，前面的文件检查与 MuJoCo 回放不依赖它。

```bash
uv run --no-sync python scripts/catalog.py "$OUT/state_s8_r100" \
  --catalog-url rerun+http://实际服务地址:端口
```

脚本使用文件 URI 注册，catalog 服务必须能读取这些路径；仅网络连通并不代表文件可访问。同一个 catalog 数据集只接受一个 state 配置，模型资产目录也只能对应一个模型。注册后重写 state 文件需要重新注册，否则索引可能过期。

## 10. 重跑与常见问题

`convert.py`、`estimate.py`、`state.py` 默认拒绝覆盖已有产物。确认需重跑时才加 `--overwrite`；重建 base 后应重跑 estimate 和 state，重建 estimate 后应重跑 state 和回放。实验参数建议用另一个 `--output-dir`，state 的 `--estimate` 也明确指向实验产物。

| 现象 | 检查/处理 |
|---|---|
| `not a square per-lens master` | 使用 `_00_` 原始文件，确认同目录有同名 `_10_`，检查录像模式 |
| 缺少 capture instant / serial | 恢复原文件名；检查原始元数据是否被导出或转码清除 |
| `audio alignment is ambiguous` | 确认同次录制、时间重叠、有共同声音、启动差不超过搜索范围；不要随意降低阈值 |
| 无 IMU 或标定字段 | 检查原始 INSV、型号和模式；普通 MP4 不包含完整输入 |
| CUDA / cuDSS / GPU flow 失败 | 检查 `nvidia-smi`、显存占用、环境及安装日志；光流至少要求约 8 GiB 空闲显存 |
| 找不到夹爪或锚点标签 | 检查 `tagStandard41h12`、实物 ID、可见性、尺寸及模型匹配 |
| `URDF sha256` 不一致 | estimate、state、replay 使用同一套模型；不能只改最后一步 |
| hold / tap 检测失败 | 检查第 1.2 节；截短录像或缺失结束动作不能靠 margin 补救 |
| `cannot tell the hands apart` | 检查锚点坐标、轨迹及双手位置关系，不要把输入顺序当左右手 |
| `gap ... between samples` | 当前 state 对插值样本间隔严格检查，最大间隔 2.5 ms；检查 IMU/估计采样和丢帧，不要直接放宽阈值 |
| MuJoCo 没有显示窗口 | 在图形桌面终端运行，或用 `MUJOCO_GL=egl` 导出 MP4 |
| EGL 渲染失败 | 检查 NVIDIA 驱动和 EGL 动态库，先运行部署验证记录中的渲染检查 |
| 已存在产物 | 核实 session 与目录后选择新目录或显式 `--overwrite` |

## 11. 环境重建与验证记录

远端工作路径：`/home/zilu/tactile-specialist`；uv：`/home/tiger/.local/bin/uv`；虚拟环境：项目内 `.venv`。不使用系统 Python 3.12 安装项目。

本次部署按实际速度选择下载源：通用 Python 包使用清华镜像，PyTorch 大包使用南京大学镜像，并逐个校验原锁文件中的 SHA256。缓存位于 `/home/tiger/.cache/specialist-wheelhouse`，下载记录在 `data/run_logs/download-fast.log`。今后优先复用缓存；必须重新下载时先测速，保持版本与哈希一致，不将某个镜像视为永远最快。

当前机器已有 uv、Python 3.14、Boost 和 GTSAM 头文件；重建虚拟环境可执行以下命令。`--frozen` 使用现有锁文件，不更新解析结果，因此先确认没有自行修改依赖声明：

```bash
cd /home/zilu/tactile-specialist
export PATH="/home/tiger/.local/bin:$PATH"
GIT_CONFIG_COUNT=1 \
GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf \
GIT_CONFIG_VALUE_0=ssh://git@github.com/ \
UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
uv sync --frozen --extra replay \
  --find-links /home/tiger/.cache/specialist-wheelhouse
```
命令级 Git 配置让模型依赖通过 HTTPS 下载，不需要 GitHub SSH 密钥。没有更改系统全局镜像配置。

原生 C++ 扩展需要在目标机器编译。本机已安装 Ubuntu `libboost-dev` 1.83，GTSAM 4.3.0 头文件缓存在 `.build/gtsam-4.3.0`；保留它可避免再次下载。迁移到全新机器还需准备 uv、Python 3.14、C++ 编译器和这些头文件。模型网格路径相对于 URDF/MJCF，不能只复制一个 XML 文件而漏掉 meshes。

修改 C++ 扩展后重建：

```bash
uv run --no-sync build-mei-factor
```

常用检查：

```bash
uv run --no-sync python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
uv run --no-sync python -c 'from specialist.vi_ba.gpu_lm import assert_backend; assert_backend()'
uv run --no-sync pytest
```

注意：测试套件用 CPU 实现替代部分 cuDSS 求解。pytest 通过不能代替实际 GPU 求解和光流验证。

### 本次部署验证（2026-11-18）

| 项目 | 实际结果 |
|---|---|
| 主机 | Ubuntu 24.04，RTX 5090 D，32 GB 显存，驱动 580.196.07 |
| 运行环境 | uv 0.13.9，Python 3.14.10，项目内 `.venv` |
| 核心依赖 | PyTorch 2.13.0+cu129、CuPy 14.1.1、GTSAM 4.3.0、MuJoCo 3.17.0 |
| 模型版本 | `specialist_description`：`9b1ab66fad576120b0b5035fb78b51c51df59420`，包含 URDF/MJCF/meshes |
| C++ 扩展 | 已在 tiger5090 编译并加载 |
| GPU 实测 | PyTorch/CuPy 数值计算、真实 cuDSS 线性求解、GPU 光流均通过 |
| 自动化测试 | 完整测试连续两次通过：379 passed；包含 state → MuJoCo → MP4 测试 |
| 静态检查 | Ruff、格式检查、mypy 全部通过；`uv pip check` 和离线锁文件检查通过 |
| 无窗口渲染 | EGL 导出双夹爪演示，960×540、30 fps、90 帧、3 秒；已检查画面 |

验证日志均在 `data/run_logs/`：`gpu-verification.log`、`pytest-final.log`、`ruff-check.log`、`ruff-format.log`、`mypy.log`、`demo-render.log`。首次完整测试在 PyTorch 后台导入阶段出现过原生段错误（`pytest-full.log`）；单独光流测试及后续两次完整测试均通过，原因未确认，保留记录以便复发时排查。测试另有 14 条上游 PyTorch 在 Python 3.14 下的弃用警告。

演示使用**合成轨迹，不是真实视频转换结果**：

```bash
cd /home/zilu/tactile-specialist
# 已生成的演示视频，可直接用视频播放器打开
ls data/processed/synthetic_demo/replay/demo.mp4

# 在 tiger5090 的图形桌面终端中查看同一份数据
.venv/bin/python scripts/replay.py \
  --state data/processed/synthetic_demo/state_s8_r100/demo.rrd --loop
```

本次实际验证了无窗口渲染；交互窗口尚未人工验收。收到第一组真实 INSV 后，仍需按第 3–8 节验证同步、标签、轨迹和起止手势。MuJoCo 回放显示夹爪位姿与开合，不会从视频重建被操作物体，也不证明接触物理正确。

## 12. 每次处理的速查顺序

1. 登录、进入项目、设置 PATH 和 `pipefail`。
2. 设置 `CAM_A`、`CAM_B`、`OUT`、锚点 ID、尺寸；检查配对文件和元数据。
3. `convert.py` → 复制日志中的实际 `BASE` 路径，设置 `SESSION_ID`。
4. `estimate.py` → 用 Rerun 检查运动与标签。
5. `state.py` → 检查有效时间窗口、左右手和样本数量。
6. `replay.py` → 在 MuJoCo 窗口查看或导出 MP4。
7. 保留原始视频、处理产物、模型版本和日志；需要时注册 catalog。

## 源码依据

- [原始流程](README.md)、[依赖配置](pyproject.toml)
- [转换入口](scripts/convert.py)、[音频同步](src/specialist/loader/audio_sync.py)
- [标记族](packages/specialist_dataset/src/specialist_dataset/fiducials.py)、[求解参数](src/specialist/vi_ba/configs.py)
- [state 生成](scripts/state.py)、[手势与插值条件](packages/specialist_dataset/src/specialist_dataset/state.py)
- [MuJoCo 回放](scripts/replay.py)、[模型仓库](https://github.com/specialist-ai/specialist_description)


## 触觉 CSV、音频事件对齐与压力回放

新增入口 `scripts/tactile.py` 可以独立转换 10×20 ADC CSV。`scripts/convert.py` 可以把同一份触觉数据写入相机 base 层，`scripts/state.py` 随后自动把它映射到所属手的 state 行。已有的无触觉数据流程仍可直接运行。

CSV 使用 UTF-8 或带 BOM 的 UTF-8，第一行是 `Rows,10,Cols,20`，随后是 `Timestamp,SensorType,r1c1,...,r10c20`。时间必须严格递增。矩阵按行排列，显示时 r1 在上、c1 在左。当前数值单位是 ADC，热图色阶在整段回放中固定。

### 先测试 CSV 接入

在 tiger5090 上运行下列命令。显式 `--offset 0` 将 CSV 第一帧放在会话第 0 秒，仅用于接入测试。真实同步需要下节的事件锚点或配套音频。

```bash
cd /home/zilu/tactile-specialist
.venv/bin/python scripts/tactile.py \
  --csv data/raw/tactile/ADC_10x20_20261201_153413.csv \
  --output data/processed/tactile_test/tactile.rrd \
  --offset 0
```

转换后可使用 Rerun 查看 `tactile/cam00/pressure`。每条样本存 200 个原始 ADC 值，同时保存 `valid` 和 `features`。特征顺序为 ADC 总和、最大 ADC、非零采样点数。CSV 中的绝对时间保存在 `source_start`，同步计算使用相对第一帧的秒数。

### 用夹取压力与声音建立时间对应

自动模式适用于压力曲线中有一个明显上升事件、音频中有一个对应明显瞬态的录制。夹取动作应直接产生可辨认的声音，声音与接触之间的人为延迟会成为同步误差。建议留出未接触的开头，并保证事件前后的采样完整。

```bash
.venv/bin/python scripts/convert.py \
  --input-insvs /path/to/camera_00.insv \
  --output-dir data/processed/session \
  --tactile-csv /path/to/ADC_10x20.csv \
  --tactile-camera 0
```

`--tactile-camera` 是 `--input-insvs` 中从 0 开始的相机下标。自动检测使用第一台输入相机的音轨作为会话时钟。多台相机继续使用原来的相机间音频同步流程。

自动模式使用总 ADC 的正向变化率识别压力事件，使用音频 RMS 的突变识别声音事件。缺少明显事件、存在多个相近强度的候选事件、压力变化落在采样断档中或音轨时间戳中断时会拒绝自动对齐，需提供经核对的事件时间。

例如 CSV 的夹取发生在第 2 秒，相机音轨中对应声音位于第 5 秒时，使用以下参数。

```bash
--tactile-pressure-events 2 --tactile-audio-events 5
```

此时 `t_session = t_csv + 3`。如果开头、结尾都有同步事件，可以提供两对锚点来估计时钟漂移。

```bash
--tactile-pressure-events 2 62 --tactile-audio-events 5 65.03
```

此时 `t_session = 1.0005 * t_csv + 2.999`。事件时间必须来自同一次录制且一一对应。压力锚点相对 CSV 第一帧计时，声音锚点使用第一台输入相机的音轨时钟。对齐参数、检测方法和事件锚点存于 base 层的 `tactile/<slot>` 元数据。

### state 数据和 MuJoCo 左上角面板

按原来的命令生成 state 层即可。每只手的新字段位于 `state/<hand>/tactile`，压力矩阵在 state 行上做线性插值。超出 CSV 覆盖范围、跨越超过 3 倍中位采样间隔的空缺、或插值端点无效时，矩阵保存 NaN，`valid` 保存 0。有效样本的 `valid` 是 1。训练时需使用这个标记屏蔽无效压力。触觉覆盖较短时，已有运动序列继续保留。

state 层包含触觉时，正常回放命令自动显示压力热图。

```bash
.venv/bin/python scripts/replay.py --state /path/to/state.rrd
.venv/bin/python scripts/replay.py --state /path/to/state.rrd \
  --output data/processed/pressure_replay.mp4
```

已有 state 文件可以额外指定带有对齐触觉的 base 或 tactile RRD。

```bash
.venv/bin/python scripts/replay.py --state /path/to/state.rrd \
  --tactile-recording /path/to/base_or_tactile.rrd \
  --output data/processed/pressure_replay.mp4
```

面板显示 10×20 热图、总 ADC、最大 ADC 和固定色阶。没有当前有效样本时显示 `NO TACTILE DATA`。桌面版使用 MuJoCo 的 `viewer.set_images`，已验证服务器安装的 MuJoCo 3.17.0 提供此接口。MP4 版把相同图像叠加到渲染帧左上角。桌面窗口缩小时会调整面板尺寸，窗口过小时暂时隐藏热图。

### 本轮验证范围

用户样例共有 27 帧，覆盖 1.552 秒，中位采样间隔约 60 毫秒。原始 CSV 已放入忽略的 `data/raw/tactile/`。目前没有对应的同一次录制音轨，真实同步精度待采集后验证。示例演示 `data/processed/tactile_demo/` 使用真实 CSV 和合成运动，时间偏移显式设为 2 秒。它用于检查数据链路和显示。

验证结果为 396 项测试通过，严格类型检查、代码检查和格式检查通过。现有 PyTorch 测试仍有 14 条弃用警告。服务器 X11 `DISPLAY=:1` 下的真实桌面回放入口已完成自动打开、更新压力面板与关闭的验证。
