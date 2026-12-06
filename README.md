# Search-R1 双跳检索与后训练实验

模型在一道题中最多发起两次搜索。每次查询交给本地 BM25，检回的段落进入上下文，随后由模型继续搜索、引用作答或拒答。训练时只在模型生成的 token 上计算策略损失。实验使用 SmolLM2-135M-Instruct，对照共享 SFT 起点、不追加 RL 的基线、答案奖励 GRPO 和证据奖励 GRPO。

## 实验结果

| 本机历史实验 | 结果 |
| --- | --- |
| 两种 GRPO 奖励 | 固定训练集、共享 SFT 权重与采样预算，每臂 24 组、96 条轨迹。答案奖励和证据奖励分别有 8、21 组出现非零梯度，其中 5、11 组同时存在合法任务奖励差异。 |
| 135M CPU 断点续训 | 连续运行 4 组与训练 2 组后跨进程恢复再运行 2 组，各完成 3 次优化器更新。最终权重与 AdamW 状态的最大绝对误差均为 0，生成 token 和随机数状态一致。 |
| 双跳留出审计 | 12 道来自 MuSiQue-Ans 的源题，每题有完整证据、删除关键第二跳、等量删除无关段落三种条件。三个策略共 108 条轨迹。完整条件下各有 1/12 题取齐两跳并有据答对，三组在完整与缺证两侧联合通过均为 0/12。 |

每种证据条件都独立运行一次。联合通过要求同一道题在完整侧有据答对、缺证侧合理拒答。复核结果支持参数发生更新及断点续训一致性；在这批留出题上没有观察到相对无额外 RL 基线的联合通过率提升。上述数字来自本项目的小规模实验，与论文作者的模型及基准成绩分别报告。

## 快速运行

从仓库根目录用 Python 3.11 或更高版本运行。前两条命令可在标准库环境离线执行。

```sh
python scripts/summarize_results.py
PYTHONPATH=src python scripts/run_offline.py --out runs/demo
```

第一条从公开的逐组训练数据和逐条件评分标记重算表中计数。第二条使用脚本策略回放 12 道训练题、6 道开发题的完整与缺证条件，输出 36 条轨迹、逐步检索记录和汇总。这个回放用于检查检索、评分及引用链，输入的查询和终答由脚本给出。

运行完整测试和训练入口可使用虚拟环境。本次验证使用 Python 3.13、PyTorch 2.9.1 与 Transformers 4.57.1。CPU、MPS 或 CUDA 需要安装与对应运行环境兼容的 PyTorch。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[train,test]'
python -m pytest -q
```

### 复跑 135M 训练

先从 [SmolLM2 官方权重](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) 取得指定版本，保存至 `models/SmolLM2-135M-Instruct`。下列命令会在本机训练并写入新的输出目录，两条 GRPO 分支均读取同一个监督检查点。

```sh
PYTHONPATH=src python -m searchr1.warmup --model models/SmolLM2-135M-Instruct --output artifacts/freeform/warmup_2epochs --epochs 2 --device cpu
PYTHONPATH=src python -m searchr1_c.train --config configs/grpo.json --arm answer --output runs/answer --device cpu
PYTHONPATH=src python -m searchr1_c.train --config configs/grpo.json --arm evidence --output runs/evidence --device cpu
```

跨进程恢复会校验 Python 哈希种子。可在同一终端的新运行目录依次执行以下命令。

```sh
export PYTHONHASHSEED=0
PYTHONPATH=src python -m searchr1_c.train --config configs/grpo.json --arm evidence --output runs/resume --device cpu --max-pairs 2 --checkpoint-every-groups 2 --stop-after-groups 2
PYTHONPATH=src python -m searchr1_c.train --config configs/grpo.json --arm evidence --output runs/resume --device cpu --max-pairs 2 --checkpoint-every-groups 2 --resume
```

`tests/test_phase_c_resume.py` 也可用小型合成张量和子进程检查保存、恢复、日志游标和配置一致性，运行这组测试无需下载预训练模型。历史真实模型实验的终态比较见 [CPU 结果记录](results/cpu_resume.json)。

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [交互与检索](src/searchr1/engine.py) · [损失掩码](src/searchr1/masking.py) | 多轮查询、回填和 token 归属。 |
| [奖励](src/searchr1/rewards.py) · [训练循环](src/searchr1_c/train.py) | 同一温度下核对采样概率，按组计算优势，跳过零优势组。 |
| [断点恢复](src/searchr1_c/resume.py) | 保存训练状态、数据指纹、优化器与随机状态，校验后恢复。 |
| [审计评分](src/searchr1_d/audit.py) · [逐轨迹评分标记](results/audit_outcomes.jsonl) | 分开计算语料存在、实际召回、引文支持、缺证拒答和配对联合表现。 |
| [数据与来源](data/source_observations.jsonl) · [许可证与第三方说明](THIRD_PARTY_NOTICES.md) | 已公开来源的训练、开发数据、标注及参考实现归属。 |

此仓库保留经验证的 135M 本地训练循环、对应的 CPU 版本与匿名评测结果。核验历史指标只需公开的结果行；使用新权重重新评测完整留出集还需要单独取得相应评测输入。源项目的 3B 正式训练尚无可报告的结果。
