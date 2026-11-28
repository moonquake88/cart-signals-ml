# Cart Signals · 组员 2 交接

本包对应第 5 页的验证与逻辑回归部分、第 6 页的 Lasso 路径与筛选结果，以及后续 RQ2 和 RQ3 的模型交接。英文简报在 `results/Member_B_Brief.pdf`。第 5 页英文讲稿在 `Slide-5-Script.md`。

## 主规格结果

| 模型 | 五折平均 AP | 全训练集保留列数 |
|---|---:|---:|
| Baseline | 0.1547 | — |
| Logistic | 0.3321 | 67 |
| Ridge | 0.3371 | 67 |
| Lasso | 0.3371 | 15 |
| Screened Ridge | 0.3374 | 53 |

Lasso 的 CV 首选 C 为 0.03，五折保留 11–15 个编码列。Screened Ridge 的筛选 C 为 1，最终 Ridge C 为 0.1。Screened Ridge 的平均 AP 比全特征 Ridge 高约 0.0003。RQ2 的测试集结论取决于后续配对评估。

## 复现

使用 Python 3.12。在解压后的 `Cart-Signals-B` 目录执行：

```sh
python -m pip install -r requirements.txt
python run_models.py
python make_brief.py
```

程序复用组员 1 的原始 CSV、`split_manifest.csv` 与 `preprocessing.py`。种子为 5001。9,864 条会话用于训练（1,526 条购买），2,466 条保留给组员 4。脚本使用 `load_training()`，模型训练、调参、作图与结果导出均基于训练集。

## 方法

- 五种模型使用相同的五折。基线为拟合样本的购买率。其余模型使用折内标准化与独热编码。每类模型按五折 AP 的算术平均值选参数，并在全训练集重拟合。折间 SD 使用总体标准差，供描述波动。
- Ridge 和 Lasso 的 C 网格为 0.001、0.003、0.01、0.03、0.1、0.3、1、3、10、30、100。C 越大，惩罚越弱。Screened Ridge 将 Lasso 筛选 C（0.01 至 100）和同一 Ridge C 网格联合搜索。有并列时取网格顺序中第一个候选。
- Lasso 使用 LIBLINEAR，`intercept_scaling=10` 以减弱截距的惩罚。无惩罚 Logistic 与 Ridge 使用 L-BFGS。筛选保留绝对系数至少为 1e-8 的编码列。保留数以编码后的列为单位，截距单独处理。系数路径在每个 C 上用全训练集重拟合，选定的 C 来自训练集五折 CV。
- 主规格排除 PageValues。另外重复了纳入 PageValues，以及移除 PageValues、BounceRates 和 ExitRates 的训练集比较，供组员 5 做敏感性分析。
- 总页数与三类页面计数线性相关。无惩罚 Logistic 的这些系数不能唯一分解。独热编码参照组随训练折可能变化，选择频率以该列实际出现的折数为分母。

## 产物与分工交接

| 文件 | 用途 |
|---|---|
| `results/selected_models.json` | 各规格的 CV 首选逻辑模型及每种模型的参数。 |
| `results/<规格>/cv_summary.csv` | 每种模型的平均 CV AP、折间 SD、参数、保留数、完整搜索和重拟合用时。 |
| `results/<规格>/cv_grid.csv` | 每个候选的逐折 AP、平均 AP、排名及单折平均拟合用时。 |
| `results/<规格>/oof_predictions.csv` | 每个选定设置的逐会话折外预测。参数来自同一轮 CV，可用于团队对齐或诊断。 |
| `results/<规格>/retention_by_fold.csv` | 每折 Lasso 和 Screened Ridge 的可用列数及保留数。 |
| `results/<规格>/selection_by_fold.csv`、`selection_frequency.csv` | 逐折筛选明细及按编码列对齐的选择频率。 |
| `results/<规格>/full_train_coefficients.csv` | 全训练集重拟合系数，数值特征按标准差计，哑变量按相对参照水平计。 |
| `results/<规格>/lasso_path.png`、`lasso_path.csv` | 系数路径图、图数据和各 C 的保留情况。 |

组员 3 可用 `cv_summary.csv` 合并逻辑模型与 RF 的 CV 对比表，并复用 `load_training()` 返回的折。网格搜索使用了折内变换缓存，用时受缓存命中和候选数量影响。若 P7 要比较单次拟合时间，可在同一环境按选定参数、相同折和同一计时口径重跑。

组员 4 可用下例重建全训练集拟合的模型。全组锁定设置后，对全部模型使用相同留出行序计算 AP、ROC AUC、Brier score、校准曲线及 2,000 次配对 bootstrap。RQ2 对比 Logistic、Ridge、Lasso 和 Screened Ridge，并比较全特征 Ridge 与 Screened Ridge。RQ3 用 JSON 中 CV 首选逻辑模型对比 RF。训练集 CV AP 用于选模，最终结论以锁定留出集上的 AP 差及区间为准。

```python
import json
from pathlib import Path
from preprocessing import load_training
from run_models import make_model

spec = "primary"
settings = json.loads(Path("results/selected_models.json").read_text())[spec]
X, y, _ = load_training()
models = {
    name: make_model(name, spec, params).fit(X, y)
    for name, params in settings["model_params"].items()
}
```

数据源为 Sakar 与 Kastro（2018）发布的 UCI Online Shoppers Purchasing Intention Dataset。原始文件与组员 1 包内文件一致。[数据及引用](https://doi.org/10.24432/C5F88Q) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
