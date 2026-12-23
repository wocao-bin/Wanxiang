# 随机过程期末作业

**历史观测与气象预报对光伏功率预测的影响**

**[查看实验报告（PDF，21 页）](docs/随机过程期末作业-实验报告-宗昕-高晗博-丁天姿.pdf)**　·　**[下载汇报 PPT（10 页，7 分钟）](docs/随机过程期末作业-汇报-宗昕-高晗博-丁天姿.pptx?raw=true)**

我们用 PVOD 的一座电站比较历史功率与气象预报的预测效果，再用三座模拟电站检验历史观测在天气平稳和突变时的作用。第三题的[提交模型](q3/solution.py)依据前一天的观测和次日预报，估计偏暗、波动和明亮三种光照状态的概率，一次给出次日 96 个时点的功率预测，单位为 MW。

| 实验 | 代码入口 | 运行后生成的主要结果 |
| --- | --- | --- |
| 第一题 · 复现滚动预测 | [reproduce.py](q12/reproduce.py) | `q12/official/test_comparison_scores.csv` |
| 第二题 · 按辐照度差异比较三种方法 | [compare.py](q12/compare.py)、[research.py](q12/research.py) | `q12/scenarios.csv`、`q12/research_results/` |
| 第三题 · 相似日法与隐马尔可夫模型 | [analog.py](q3/analog.py)、[hmm_model.py](q3/hmm_model.py)、[research.py](q3/research.py) | `q3/research_results/` |
| 第三题 · 三状态模型与消融实验 | [solution.py](q3/solution.py)、[validate_final.py](q3/validate_final.py)、[verify_scores.py](q3/verify_scores.py) | `q3/final_results/summary.csv` |

## 准备数据

从 GitHub [下载完整仓库 ZIP](https://github.com/wocao-bin/Wanxiang/archive/refs/heads/main.zip) 并解压，或用 Git 克隆仓库。下列命令使用 Windows PowerShell，从包含 `packages/` 和 `pv-forecast/` 的仓库根目录开始。所需数据已随仓库提供，解压后可以直接进入下一节。

- 前两题使用仓库内的 [PVOD 电站数据](../packages/energy-expert/dataset/PVOD/station00.csv)。
- 第三题的 [`q3/run.py`](q3/run.py) 和 [`q3/train.csv`](q3/train.csv) 是课程发放的原版评测程序和公开训练数据。课程原始 `solution.py` 保存为 [`q3/baseline.py`](q3/baseline.py)，小组提交的模型为 [`q3/solution.py`](q3/solution.py)。

如需核对或恢复第三题的三份课程文件，可将老师发放的 `Wanxiang_PV_Student.zip` 放在仓库目录旁，执行 `python pv-forecast/prepare.py ../Wanxiang_PV_Student.zip`。[核对脚本](prepare.py)会逐字节比较已有文件，只补回缺失文件。

## 快速验证第三题

预测接口为 `fit(train)` 和 `predict(models, history, forecast)`。每次输入同一电站过去 7 天的 672 条历史记录，以及次日 96 条气象预报。快速验证使用 Python 3.14 和 [NumPy、pandas 依赖清单](q3/requirements.txt)。若已装好依赖，在 `pv-forecast/q3/` 下执行 `python run.py` 即可查看默认验证分数。

```powershell
py -3.14 -m venv .venv/score
$score = (Resolve-Path .venv/score/Scripts/python.exe).Path
& $score -m pip install -r pv-forecast/q3/requirements.txt
Push-Location pv-forecast/q3
& $score run.py
& $score check_interface.py
Pop-Location
```

课程默认的 12 个站日上，昨日同期法的 nMAE 为 **2.4727%**，三状态模型为 **1.3155%**。接口测试另用 36 个样本检查 3,456 个输出、样本调用顺序和时间平移对预测的影响。

### 只用公开训练数据复算第三题

完成上面的准备后，从仓库根目录执行。这里直接调用课程原始评测接口，无需下载已有的回测结果。

```powershell
& $score pv-forecast/q3/validate_final.py
& $score pv-forecast/q3/verify_scores.py
& $score pv-forecast/q3/replay_blocks.py
```

前两个脚本生成四轮预测，核对源文件和 78,048 个时点的实测值，并重新计算 813 个站日的六种方法误差。最后一个脚本按每站 12 个八天样本做三轮回测，每轮在预测期前拟合一次。各项指标都包含夜间。结果写入 `pv-forecast/q3/final_results/`。

| 每轮首末预测日 | 站日数 | 课程岭回归 | 七天相似日法 | 三状态模型 |
| --- | ---: | ---: | ---: | ---: |
| 3 月 26 日至 6 月 22 日 | 36 | 4.1646% | 3.5580% | 3.1181% |
| 6 月 30 日至 9 月 26 日 | 36 | 3.5156% | 2.6047% | 2.4214% |
| 10 月 4 日至 12 月 31 日 | 36 | 2.7955% | 1.9915% | 1.7333% |
| **三轮合计** | **108** | **3.4919%** | **2.7181%** | **2.4243%** |

表中为 `block_scores.csv` 中 `shift=0` 的日程。把抽样日期整体提前一至七天，三轮的三站平均误差仍低于两种对照。分站看，原日程后两轮的 C 站是七天相似日法更准。各日程的训练期有重叠，结果只用于比较抽样日期的影响。

## 复现实验

完整实验使用独立的 Python 3.11 环境，三道题的依赖版本见 [`q12/requirements.txt`](q12/requirements.txt)。前两题默认读取仓库自带的 [`packages/energy-expert/`](../packages/energy-expert/)，该目录与报告记录的[上游版本](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8)一致。下载 ZIP 后也能运行，无需另建 Git 工作目录。

```powershell
py -3.11 -m venv .venv/study
$study = (Resolve-Path .venv/study/Scripts/python.exe).Path
& $study -m pip install -r pv-forecast/q12/requirements.txt
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:LOKY_MAX_CPU_COUNT = '4'

& $study pv-forecast/q12/reproduce.py
& $study pv-forecast/q12/research.py
```

第一条实验命令会自动运行第二题的 `compare.py`。下面的命令复现第三题的完整对照实验，包括相似日法、隐马尔可夫模型、三状态模型和消融实验。`research.py` 会读取 `evaluate.py` 的结果，随后再次运行 `validate_final.py` 时会交叉核对两种对照方法和天气分组。

```powershell
Push-Location pv-forecast/q3
& $study evaluate.py
& $study research.py
& $study validate_final.py
& $study verify_scores.py
Pop-Location
```

### 公开训练数据上的逐日回测

一个站日指一座电站一天的 96 个时点。按电站装机容量归一化平均绝对误差，再对三座电站等权平均。nMAE 越低，预测越准。

| 2025 年评测时段 | 站日数 | 课程岭回归 | 七天相似日法 | 三状态模型 |
| --- | ---: | ---: | ---: | ---: |
| 4 月 4 日至 11 月 29 日 | 720 | 3.4284% | 2.7658% | **2.3716%** |
| 12 月全月 | 93 | 2.0672% | 1.6745% | **1.4755%** |

前三轮共 720 个站日，前两轮用于开发三状态模型。输入精度修正实验使用了后两轮的部分日期，原始输入下修正前后的预测逐点一致。判断天气状态时去掉预报的短时波动，三状态模型的 nMAE 从 2.3716% 升至 2.8179%。课程正式盲测另由教师在后续数据上离线评分。

### 补充分析与绘图

完成上述三题后，从仓库根目录运行。图表写入 `pv-forecast/report/`，中文字体优先使用微软雅黑。分块重抽样使用随机种子 42，HMM 初始聚类使用 11、29、47，预报扰动实验使用 1703。

```powershell
New-Item -ItemType Directory -Force pv-forecast/report | Out-Null
& $study pv-forecast/q3/sensitivity.py
& $study pv-forecast/q3/audit.py
& $study pv-forecast/q3/diagnose_final.py
& $study pv-forecast/q3/robustness.py
& $study pv-forecast/research_figures.py
```

## 数据与方法来源

- 前两题使用 [Yao 等人发布的 PVOD 数据集](https://doi.org/10.1016/j.solener.2021.09.050)和 [Wanxiang 路线 B](../packages/energy-expert/)。
- 第三题的相似日法借鉴了 [Alessandrini 等人用预报筛选历史样本的思路](https://doi.org/10.1016/j.apenergy.2015.08.011)，另加入前一天和过去七天的实测光照信息。
- 隐马尔可夫模型的参数估计参考 [Rabiner 对 Baum–Welch 算法的介绍](https://doi.org/10.1109/5.18626)。
