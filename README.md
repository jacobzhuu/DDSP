# DDSP 论文复现（非官方）

本仓库是对论文 **Diversity-aware Dual-promotion Poisoning Attack on Sequential Recommendation**（SIGIR 2025, arXiv:2504.06586）的个人复现实验代码与脚本整理。

## 项目情况（简述）

- 目标：复现 DDSP 在序列推荐场景下的数据投毒攻击实验流程。
- 当前实现：
  - 统一入口：`SELFRec.py`
  - 数据集配置：`conf/ddsp_beauty.conf`、`conf/ddsp_sports.conf`、`conf/ddsp_toys.conf`
  - 批量复现脚本：`scripts/run_paper_repro.sh`
  - 结果汇总脚本：`scripts/summarize_paper_repro.py`
- 当前本地进度（截至 2026-02-23）：
  - `runs/paper_repro_sigir25` 下已完成 `amazon-beauty | SASRec | greedy | 5 seeds` 的日志与统计汇总（见 `runs/paper_repro_sigir25/results/`）。

## 目录说明

- `conf/`: 复现配置文件
- `data/`: 数据读取与基础数据结构
- `dataset/`: 数据集与（可选）生成的投毒数据
- `model/`: 推荐模型与攻击模型实现
- `scripts/`: 批量运行与汇总脚本
- `runs/`: 复现实验运行产物（日志、配置快照、结果汇总）

## 如何复现

### 1) 环境准备

建议使用 Python 3.8（或与当前环境一致的 3.x 版本）：

```bash
conda create -n ddsp-repro python=3.8 -y
conda activate ddsp-repro
pip install torch numpy scipy scikit-learn matplotlib tqdm numba
```

说明：如果运行时提示缺少依赖，请按报错补充安装。

### 2) 数据准备

仓库当前使用以下数据路径（已在配置中指定）：

- `dataset/amazon-beauty/train.txt` / `test.txt`
- `dataset/amazon-Sports_and_Outdoors/train.txt` / `test.txt`
- `dataset/amazon-Toys_and_Games/train.txt` / `test.txt`

数据格式为每行一个用户及其交互序列（空格分隔），示例：`user_id item1 item2 ...`。

### 3) 单次运行（示例）

```bash
python SELFRec.py -c conf/ddsp_beauty.conf
```

可替换为 `conf/ddsp_sports.conf` 或 `conf/ddsp_toys.conf`。

### 4) 批量复现（论文设置网格）

脚本默认遍历：
- dataset: beauty / sports / toys
- victim: SASRec / CL4SRec
- generator: greedy / beam
- seed: 2020~2024

```bash
bash scripts/run_paper_repro.sh paper_repro_sigir25
```

运行完成后会自动调用汇总脚本，结果输出到 `runs/paper_repro_sigir25/results/`。

### 5) 单独汇总已有日志

```bash
python scripts/summarize_paper_repro.py --run-dir runs/paper_repro_sigir25
```

将生成：
- `per_run_metrics.csv`
- `mean_std_metrics.csv`
- `summary.txt`

## 论文声明

- 本仓库作者 **不是** 论文作者，本仓库仅用于个人学习与复现实验。
- 论文版权与学术贡献归原论文作者所有。
- 如果你在研究中使用了本仓库，请同时引用原论文。

参考论文信息：

- Yuchuan Zhao, Tong Chen, Junliang Yu, Kai Zheng, Lizhen Cui, Hongzhi Yin.
  **Diversity-aware Dual-promotion Poisoning Attack on Sequential Recommendation**.
  SIGIR 2025. arXiv:2504.06586.

