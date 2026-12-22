# LI-JEPA 542.60M · LIBERO

[模型与权重](https://huggingface.co/XUDONG725/LI-JEPA-542.60M) · [技术报告 PDF](https://huggingface.co/XUDONG725/LI-JEPA-542.60M/resolve/main/LI-JEPA-542.60M.pdf) · [网络定义](li_jepa/model.py) · [推理接口](li_jepa/policy.py)

本仓库提供 LI-JEPA 单臂机器人策略 `w16-5500` 的 PyTorch 架构与推理代码。加载公开的 EMA 检查点即可运行单次决策。接入 LIBERO 时，控制器使用最近五步动作，每五步重新规划。项目可独立安装，不需要原训练目录或 Minecraft 代码。

| 实验 | 记录 |
| --- | --- |
| 策略参数 | 542,595,574，不含离线冻结的文本编码器 |
| 训练示范 | LIBERO 40 项任务，每项 50 条 |
| 优化 | 5,500 次更新，批量 128，一个训练种子 |
| LIBERO-Plus | 6,350 / 10,030（63.31%） |

该成绩来自原实验的闭环评测。每个变体取第一个初态执行一次。训练使用过基础任务，未用 Plus 变体微调。这里提供策略和控制接口，完整训练与评测调度脚本未收录。

## 快速验证

在仓库根目录使用 Python 3.10 或更高版本。CPU 路径在 Python 3.11 和 PyTorch 2.8 上测试过。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m li_jepa.infer --smoke
```

首次调用从 Hugging Face 下载固定版本的 `policy.pt`（约 2.17 GB），之后使用本地缓存。`--smoke` 用合成输入检查模型能否正常前向，输出中应该有 `"actions_shape": [10, 7]` 及 `"intent_shape": [128]`。这些测试动作不应发送到实体机器人。

若已有 [policy.pt](https://huggingface.co/XUDONG725/LI-JEPA-542.60M/resolve/8738b5c92818b77ef16d61fd9f7cbaa360dd22be/policy.pt)，可完全离线使用本地文件。

```bash
python -m li_jepa.infer --smoke --checkpoint /path/to/policy.pt
```

加载器核对 SHA-256，再通过 `torch.load(weights_only=True, mmap=True)` 加载，并严格匹配模型参数。文件包含 `net`、`mu`、`std` 与 `scale`。支持 `--device cpu` 和 `--device cuda`，默认 CPU。

## 使用真实观测

### 方式一 · 从 NPZ 运行单次决策

输入文件由调用方提供。每个数组对应一条观测，不带批量维度。

| 键 | 形状 | 内容 |
| --- | --- | --- |
| `rgb` | `(2,128,128,3)` | uint8 RGB，固定相机在前、腕部相机在后。沿用 LIBERO 原始方向，不额外翻转 |
| `state` | `(12,)` | 原始末端位置 3 维、夹爪关节 2 维、机械臂关节 7 维 |
| `history` | `(N,7)` | 可选。按时间排列的已执行动作，取最后五步，左侧补零。回合开始可省略 |
| `language` | `(768,)` | L2 归一化的 SigLIP 文本向量。使用 `--instruction` 时可以省略 |

```bash
python -m li_jepa.infer --input observation.npz --output prediction.npz
```

如果只有文字指令，安装可选依赖。提供 `--instruction` 时会覆盖输入文件中的语言向量。首次编码会下载 [SigLIP](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed)。离线运行时用 `--siglip-dir` 指向已下载的模型目录，并提供本地策略权重。

```bash
python -m pip install -e '.[text]'
python -m li_jepa.infer --input observation.npz \
    --instruction "pick up the black bowl and place it on the plate" \
    --output prediction.npz
```

`prediction.npz` 内的 `actions` 为 10 × 7 的动作块，已恢复到环境单位。前六维在 [−1, 1] 内，第七维为 ±1。`intent` 为 128 维预测向量。策略内部完成状态和历史动作的标准化，调用方无需重复处理。

### 方式二 · 接入 LIBERO 控制循环

以下示例假设调用方已有 LIBERO 环境 `env`、任务初态和稳定后的观测 `obs`，以及该任务的英文指令 `instruction`。复用同一份策略，每个新指令编码一次。也可以用已缓存的 `language` 向量直接构造控制器。

```python
import numpy as np
from li_jepa import Controller, Policy, encode_text, libero_observation

policy = Policy(device="cpu")
language = encode_text(instruction)
controller = Controller(policy, language)

# 可选，保存首帧供命令行使用
rgb, state = libero_observation(obs)
np.savez("observation.npz", rgb=rgb, state=state, language=language)

for _ in range(230):  # LIBERO-10 (Long) 使用 320
    action = controller.act(obs)
    obs, reward, done, info = env.step(action.astype(np.float64))
    if env.check_success() or done:
        break
controller.reset()
```

`Controller.act` 假定返回的动作会原样执行。更换回合时调用 `reset()`，更换任务指令时重新创建控制器。若外部还有动作过滤或中断逻辑，请直接调用 `policy.predict(rgb, state, language, history)` 并传入真实执行历史。原评测在控制开始前使用三步全零动作稳定场景，每个控制步检查成功条件。上面的接口示例尊重环境的 `done` 标记，不能代替原评测协议。

## 模型结构

```text
双相机 → 共享 ResNet-18 前三阶段 → 128 个空间向量 + 192 维关键点
语言指令 + 本体状态 + 过去动作 → 384 维上下文
                  ↓
Duet Relay → 动作写入、6 个计划向量、行列混合与水平反射
                  ↓
空间特征汇聚 → 6,144 维特征 → 预测 128 维未来动作表示
                  ↓
6 个计划查询读取 4 个潜向量片段 → 残差更新 → 10 × 7 动作
```

训练教师对未来六步示范动作进行编码。学生仅根据当前信息预测这一表示。推理无需教师。`WideLI(16)` 是底层模型，接收批量化、归一化的输入。`Policy` 封装了权重校验、预处理和输出还原。

## 测试

```bash
python -m unittest discover -s tests -v
LI_JEPA_CHECKPOINT=/path/to/policy.pt python -m unittest discover -s tests -v
```

默认离线测试检查模型形状、参数量、输入顺序、历史补零、五步重规划、回合重置和损坏权重拒绝。配置 `LI_JEPA_CHECKPOINT` 后还会加载实际权重并验证输出。
