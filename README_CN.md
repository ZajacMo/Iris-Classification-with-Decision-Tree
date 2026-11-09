# 鸢尾花分类基准测试

*[English | README.md](README.md)*

在经典 UCI 鸢尾花数据集上对多种分类器进行**可复现**的对比实验，以决策树为核心。

> **本仓库的目的。** 教学示例通常止步于"决策树准确率 93%"，但这个数字本身说明不了多少问题：
> 在这样的小数据集上，单次训练/测试划分噪声很大，**更差**的模型也可能碰巧胜出。因此本仓库让所有
> 分类器在**同一套评估协议**下比较——重复分层交叉验证——使结论反映模型本身的质量，而非划分运气。
> 同时引入多数类 `DummyClassifier` 作为下限，使准确率数字具备可解释性，而不只是"很高"。

---

## 目录

- [数据集](#数据集)
- [实验结果](#实验结果)
- [安装](#安装)
- [快速开始](#快速开始)
- [命令行选项](#命令行选项)
- [输出产物](#输出产物)
- [项目结构](#项目结构)
- [评估协议](#评估协议)
- [可复现性](#可复现性)
- [测试](#测试)
- [项目历程](#项目历程)
- [许可证](#许可证)

---

## 数据集

[UCI Iris 数据集](https://archive.ics.uci.edu/dataset/53/iris)，由 Edgar Anderson 采集、
Ronald Fisher 分析。

| 属性 | 值 |
|---|---|
| 样本数 | 150（每类 50） |
| 特征数 | 4 个数值特征：花萼长/宽、花瓣长/宽（厘米） |
| 类别 | `setosa`、`versicolor`、`virginica` |
| 缺失值 | 无 |
| 许可 | 公有领域（UCI 上标注 CC BY 4.0） |

数据已随仓库提供于 `data/iris.csv`（含 `species` 目标列），运行无需联网下载。

**引用格式。** 若在自己的工作中使用该数据集，请引用：

> Fisher, R. A. (1936). The use of multiple measurements in taxonomic
> problems. *Annals of Eugenics*, 7(2), 179–188.
> <https://doi.org/10.1111/j.1469-1809.1936.tb02137.x>

---

## 实验结果

以下结果由本仓库在提交默认值下测得（`--cv 5 --repeats 5 --seed 42`，每个模型 25 折）。
执行 `python main.py` 即可复现。

### 分类器基准对比

25 折交叉验证的平均准确率，以及折间标准差：

| 模型 | 平均准确率 | 标准差 | 训练集准确率 |
|---|---|---|---|
| SVC (RBF) | 0.9560 | 0.0419 | 0.9867 |
| RandomForest | 0.9547 | 0.0351 | 1.0000 |
| LogisticRegression | 0.9533 | 0.0377 | 0.9733 |
| KNN (k=5) | 0.9520 | 0.0299 | 0.9533 |
| **DecisionTree** | **0.9387** | **0.0418** | 1.0000 |
| Dummy（多数类） | 0.3333 | 0.0000 | 0.3333 |

**结论解读。** 四个非树模型之间统计上无法区分——它们的误差范围高度重叠。决策树略低
（约 1.7 个百分点），并且除 dummy 外它是唯一在训练集上完美拟合的模型（训练准确率 1.0000
对测试准确率 0.9387），这正是小数据集过拟合的典型特征。dummy 的 0.3333 是多数类下限：
成绩接近该值意味着模型没有学到任何东西。

### 基础模型与调优模型对比

| 配置 | 评估方式 | 准确率 |
|---|---|---|
| 基础模型（`max_depth=2`、`min_samples_split=10`） | 单次留出测试集 | 0.9333 |
| 调优模型（`max_depth=3`、`min_samples_split=2`、`criterion=gini`、`max_features=sqrt`） | 5×3 重复分层交叉验证 | 0.9633 ± 0.0360 |
| 调优模型 | 单次留出测试集 | 0.9333 |

调优模型在交叉验证下（0.9633）高于基础模型在单次测试集上的成绩（0.9333），但两者在
**那一次划分**上都只报出 0.9333。这正是本对比的意义所在：**单次划分无法区分二者**，
而 25 折可以。调优模型的 `± 0.0360` 波动范围也说明，基础模型那个"看起来相同"的分数
从来就不是二者等价的证据。

> 请注意调优模型两个数字之间的不对称。交叉验证结果（0.9633）是对泛化能力的诚实估计；
> 单次划分结果（0.9333）只是从该分布中抽取的一个样本，恰好落在更低处。

---

## 安装

需要 Python 3.9 或更高版本（推荐 3.11+）。

```bash
git clone https://github.com/ZajacMo/Iris-Classification-with-Decision-Tree.git
cd Iris-Classification-with-Decision-Tree

python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

---

## 快速开始

```bash
# 完整运行：基础模型 + 调优模型 + 6 模型基准对比
python main.py

# 快速运行：缩小搜索网格、减少重复次数
python main.py --quick

# 自定义评估协议
python main.py --cv 10 --repeats 10 --seed 7

# 中文图表标签（未安装中文字体时自动回退为英文）
python main.py --lang zh

# 指定数据集与输出目录
python main.py --data path/to/data.csv --output-dir out/
```

运行过程会在标准输出打印数据集摘要、基础模型与调优模型准确率、基准对比表格，
以及一份 JSON 摘要。

---

## 命令行选项

| 选项 | 默认值 | 说明 |
|---|---|---|
| `--data` | `data/iris.csv` | CSV 数据集路径。 |
| `--seed` | `42` | 控制划分与模型构建的随机种子。 |
| `--cv` | `5` | 每轮重复的交叉验证折数（≥ 2）。 |
| `--repeats` | `5` | 交叉验证重复轮数（≥ 1）。 |
| `--output-dir` | `results/` | 产物输出目录。 |
| `--n-jobs` | `1` | scikit-learn 并行度。此数据集规模下建议保持 `1`。 |
| `--lang` | `en` | 图表标签语言：`en` 或 `zh`。 |
| `--quick` | 关闭 | 缩小搜索网格并使用 2 轮重复，用于快速运行。 |

---

## 输出产物

所有产物写入 `--output-dir`（默认 `results/`）。该目录已被 git 忽略，仓库保持干净，
每次运行自行生成对应产物。

| 文件 | 内容 |
|---|---|
| `base_model_metrics.txt` | 基础决策树：参数、训练/测试准确率、分类报告。 |
| `improved_model_metrics.txt` | 调优决策树：最优参数、交叉验证准确率 ± 标准差、分类报告。 |
| `confusion_matrix.png` | 基础决策树混淆矩阵。 |
| `decision_tree.png` | 基础决策树结构图。 |
| `feature_importance.png` | 基础决策树特征重要性。 |
| `improved_*.png` | 调优模型对应的上述三张图。 |
| `benchmark_comparison.png` | 全部模型带误差条的柱状对比图。 |
| `benchmark_results.json` | 机器可读的完整结果（见下）。 |

### `benchmark_results.json`

```json
{
  "models": [
    {
      "name": "DecisionTree",
      "mean_accuracy": 0.938667,
      "std_accuracy": 0.041825,
      "fold_accuracies": [1.0, 0.966667, "..."],
      "train_accuracy": 1.0,
      "fit_seconds": 0.001673
    }
  ],
  "dataset": { "n_samples": 150, "class_counts": { "...": 0 } },
  "evaluation": { "cv_folds": 5, "repeats": 5, "seed": 42, "scoring": "accuracy" },
  "tuned_decision_tree": { "best_params": {}, "cv_mean_accuracy": 0.963333 },
  "baseline_decision_tree": { "held_out_test_accuracy": 0.933333 }
}
```

所有模型使用相同的字段结构，可直接被 notebook 或下游报表消费。非有限值写作 `null`
而非 `NaN`，以保证文件是合法 JSON。

---

## 项目结构

```
iris_classification/
├── main.py                 # 命令行入口与流程编排
├── data/
│   └── iris.csv            # UCI 鸢尾花数据集（公有领域）
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # 数据加载、结构校验、分层划分
│   ├── model_trainer.py    # 基础决策树
│   ├── model_improver.py   # 网格搜索 + 交叉验证评估
│   ├── benchmark.py        # 统一协议下的多模型对比
│   └── visualization.py    # 图表（默认英文）
├── tests/                  # pytest 测试套件
├── requirements.txt
└── LICENSE
```

每个模块职责单一，也可独立导入使用：

```python
from src.benchmark import run_benchmark, results_to_frame
from src.data_loader import load_and_split_data

X_train, X_test, y_train, y_test = load_and_split_data("data/iris.csv")
results = run_benchmark(X_train, y_train, cv_folds=5, n_repeats=5)
print(results_to_frame(results).to_string(index=False))
```

---

## 评估协议

- **划分。** 使用带 `stratify=y` 的 `train_test_split`，保证每类都保留 20% 的测试比例。
  在本数据集上，不分层划分可能导致 `virginica` 在测试集中严重不足。
- **模型选择。** `GridSearchCV` 仅在训练集内部进行；测试集在调参过程中绝不被访问。
- **报告指标。** 调优模型的头条数字是**训练集**上*重复*分层交叉验证
  （`RepeatedStratifiedKFold`）的均值与标准差，而非单次留出得分。
- **标准化。** 逻辑回归、KNN 与 SVM 均包装在 `StandardScaler` 管道中。否则以厘米为单位的
  花萼长度（范围约 4–8）会主导距离度量，显著削弱这些模型的表现。
- **下限基准。** `DummyClassifier(strategy="most_frequent")` 给出多数类下限（0.3333），
  使其余数字具备可解释性。

---

## 可复现性

- 所有随机性由 `--seed`（默认 `42`）控制：训练/测试划分、交叉验证折分配与模型构建。
- `RepeatedStratifiedKFold` 的外层循环使用 `random_state + 1`，使评估折与搜索折相互独立。
- 依赖版本在 `requirements.txt` 中固定。
- 使用相同种子与选项重复执行 `python main.py`，可复现完全一致的准确率。

---

## 测试

```bash
pip install -r requirements.txt
python -m pytest -v
```

测试覆盖：数据集完整性（150 行、3 类、4 个特征、无缺失值）、分层划分的正确性与互斥性、
基础模型确实遵循传入参数、调优模型不劣于基础模型、基准对比输出合法 JSON，
以及一次完整的命令行端到端运行。

测试使用小型合成 CSV 固件（fixture），因此整个套件约 20 秒即可完成，且完全无需联网。

CI 在 **ubuntu-latest** 与 **windows-latest** 两个平台运行测试。Linux 这一路很关键：
图表标签默认使用英文，正是为了让图形在两个平台呈现一致，而不必依赖 Windows 独有的
`SimHei` 字体。（`--lang zh` 仍然可用，在未安装中文字体时会优雅回退。）

---

## 项目历程

最初是两个模型的对比（浅层决策树 vs 调优决策树）。后续重构为基准测试：统一评估协议、
显式的多数类下限，以及跨平台测试。

此过程中修复的主要问题：

- `train_decision_tree` 会忽略自身的 `max_depth` / `min_samples_split` 参数，始终使用硬编码值。
- 调优模型的头条准确率来自单次留出划分，噪声过大，不足以比较两种配置。
- 图表标签依赖仅限 Windows 的 `SimHei` 字体，导致 Linux 与 macOS 下图形显示异常。

---

## 许可证

MIT —— 见 [LICENSE](LICENSE)。

随仓库提供的数据集属于公有领域，其来源信息见[数据集](#数据集)。
