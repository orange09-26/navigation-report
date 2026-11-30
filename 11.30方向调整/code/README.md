# 最小实验代码

这里只保留当前方向的核心脚本，模型权重和大量中间结果没有放进仓库。

```bash
pip install -r requirements.txt
PYTHONPATH=. python3 pilot.py
PYTHONPATH=. python3 unet_pilot.py
PYTHONPATH=. python3 ensemble_selector_pilot.py
```

- `pilot.py`：生成部分地图、宏观分支和离线决策指标；
- `unet_pilot.py`：训练小型 U-Net ensemble；
- `planner_loss_pilot.py`：加入 cost-to-go 和分支排序损失；
- `branch_rank_pilot.py`：直接训练分支排序头；
- `reranker_pilot.py` / `nonlinear_reranker_pilot.py`：候选分支重排；
- `ensemble_selector_pilot.py`：判断何时使用预测、何时回退；
- `make_report_plots.py`：生成汇报图。

注意：这些脚本依赖原导航项目中的 `mapgpt_v5.py`、`mapgpt_v6.py`、`mapgpt_v7.py` 和地图生成器，运行前需要把这些文件放在 `PYTHONPATH` 中。
