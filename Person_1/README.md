# Cart Signals · 组员 A 交接

本目录涵盖数据核查、训练集探索和全组共用的预处理。英文简报在 `results/Member_A_Brief.pdf`，两幅分面图合在一张可直接插入幻灯片的图片 `results/browsing_and_purchase.png` 中。代码和图表可离线使用包内的原始数据复现。

## 可放进汇报的发现

训练集含 9,864 次会话，其中 1,526 次购买，购买率为 15.47%。下表均为各组中位数。时长沿用数据源的计量单位。

| 指标 | 购买会话（1,526 次） | 未购买会话（8,338 次） |
|---|---:|---:|
| 商品页浏览数 | 28 | 16 |
| 三类页面总浏览数 | 32 | 18 |
| 商品页停留时长 | 1,104.20 | 502.46 |
| 每页平均停留时长 | 35.92 | 28.24 |
| 跳出率 | 0.00% | 0.43% |
| 退出率 | 1.58% | 2.86% |

商品页浏览数为 0–5 时，1,907 次会话中有 87 次购买（4.6%）。浏览 76 页及以上时，961 次中有 277 次购买（28.8%）。退出率超过 10% 的 890 次会话中只有 5 次购买（0.6%）。这些是单个网站完整会话的未调整关联。控制访客、月份等因素后的预测价值由后续模型评估。

**英文汇报口径（约 25 秒）**

> We explored 9,864 training sessions and reserved 2,466 sessions for final evaluation. In the training data, the purchase rate was 4.6% for visits with up to five product pages and 28.8% for visits with at least 76. These are descriptive associations. We excluded PageValues from our primary inputs because its calculation draws on transaction value.

## 数据核查与处理决定

- 原表共 12,330 行、17 个预测变量和 1 个结果变量。正例 1,908 条（15.47%）。所有字段均无缺失，数值字段均有限且非负。会话 ID 为官方 CSV 去掉表头后从 1 起计的原始行号。代码先校验文件的 SHA-256，再按行号关联。
- 按所有原始字段比较，有 125 行与各自较早出现的一行完全相同。UCI 说明每次会话来自不同用户，原文件也没有用户 ID 可供核对，因此保留全部会话。ID 和折号只用于定位数据。
- 训练集中，商品页时长中位数为 591.9，第 99 百分位数为 8,702.8，最大值为 63,973.5。保留长时会话并报告中位数。7 个类别字段中有 18 个取值各占训练集不到 1%；其中访客类型 Other 有 74 条。详细分母见 `results/categories_train.csv`。
- 总页数等于管理页、信息页、商品页三类计数之和。每页平均时长等于三类时长之和除以总页数。训练集的 4 条零页会话取每页时长 0。
- 主要分析剔除 `PageValues`。代码保留了加入该字段、移除全部三个分析平台指标两种规格，供小组做敏感性分析。

## 给建模组员

使用 `data/split_manifest.csv` 锁定训练集及留出集。训练集按原始行号升序排列，`cv_fold` 为 1–5，表示对应记录在哪一折用于验证。留出集折号为空。各模型复用同一份清单。如果小组此前在别处固定过划分，可先按原始行号核对两份清单。

下面的 Python 代码可从本目录运行。将返回的原始字段直接交给整条建模流水线，编码和标准化就会在每次训练折上重新拟合。

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from preprocessing import load_training, make_preprocessor

X, y, cv = load_training()
ridge = Pipeline([
    ("prep", make_preprocessor(model="logistic", spec="primary")),
    ("model", LogisticRegression(penalty="l2", max_iter=2000)),
])
# 演示怎样接入统一划分。候选 C 可按小组建模计划设置。
search = GridSearchCV(ridge, {"model__C": [0.1, 1, 10]},
                      scoring="average_precision", cv=cv)
# 组员 B 运行 search.fit(X, y) 后可取编码列名：
# names = search.best_estimator_.named_steps["prep"].get_feature_names_out()
```

| 参数 | 取值和用途 |
|---|---|
| `model="logistic"` | 在训练折对数值列做标准化，类别做独热编码。 |
| `model="forest"` | 保留数值原尺度，类别做相同的独热编码。 |
| `spec="primary"` | 排除 PageValues，保留 BounceRates 和 ExitRates。 |
| `spec="with_pagevalues"` | 纳入全部三个分析平台指标。 |
| `spec="without_analytics"` | 同时排除 PageValues、BounceRates 和 ExitRates。 |

操作系统、浏览器、地区、流量来源按类别编码，连同月份、访客类型和周末标记共七列。每折为其训练数据中每个类别字段的第一个排序取值保留参照位，验证时首次出现的取值按该字段全零编码。稀有类别在不同折中可能使列名不同。汇总 lasso 选择频率时，应按列名对齐，并注明哪些折中该列可用。特征筛选应置于 `prep` 之后、最终估计器之前，在同一条流水线内训练。

总页数与三类原始计数存在精确线性关系。无惩罚逻辑回归可用于预测比较，但这四个系数无法唯一分解，逐项解释时需要注明。做分组置换时，可在原始输入上按同一行顺序联合置换组内列，再经过流水线重算衍生量。只有全组锁定设置后，评估成员才调用 `load_holdout()`。

## 复现

在解压后的本目录执行。使用 Python 3.12，以下依赖版本与生成交付物时一致。

```sh
python -m pip install -r requirements.txt
python run_analysis.py
```

脚本核对原文件，按随机种子 5001 重建 80/20 分层划分及训练集分层五折，并与已保存清单核对。已有清单不一致时会报错。随后重新生成简报、图和明细。

| 文件 | 内容 |
|---|---|
| `data/online_shoppers_intention.csv` | UCI 官方原始 CSV，保留原始行序和字节。 |
| `data/split_manifest.csv` | 每个会话的训练/测试归属及训练折号。 |
| `preprocessing.py` | 读取训练/留出集、特征工程、编码及标准化。 |
| `run_analysis.py` | 数据核查、训练集探索、制图及生成英文简报。 |
| `results/source_audit.csv` | 原始字段、类型、缺失数与主模型纳入情况。 |
| `results/numeric_train.csv` | 训练集总体、购买组、未购买组的数值分布。 |
| `results/categories_train.csv` | 各类别样本量、占比、购买数与购买率。 |
| `results/chart_data_train.csv` | 图中每个区间的会话数、购买数和购买率。 |

数据由 C. Sakar 与 Y. Kastro 于 2018 年发布，许可为 CC BY 4.0。本包原样附带原始数据，另提供本项目生成的划分、衍生变量定义与汇总结果。[UCI 数据集与引用](https://doi.org/10.24432/C5F88Q) · [数据许可](https://creativecommons.org/licenses/by/4.0/)
