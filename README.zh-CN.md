# BESS Dispatch Lab：澳洲真实电价与储能调度

**v0.2 已接入 AEMO 的 NSW1 2025 年真实批发电价。**
默认界面比较预测驱动的滚动优化、真实数据重新训练的 DQN、原合成数据 DQN 的直接迁移，以及简单规则和理想优化上界。

**新增交互实验：** 在左侧选择 `Run an interactive experiment`，可修改电池参数，选 1–7 个测试日，
点击运行后重新计算全部 11 个策略。DQN 使用已有权重做新决策，MPC 重新求解；改变设备参数会标注模型迁移。
数据已附，无需另找。GitHub 是代码下载页，目前没有公共在线服务。
第一次使用请看[直白版使用与数据指南](docs/QUICKSTART.zh-CN.md)。

## 运行

在项目目录内运行，建议 Python 3.11：

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

已附数据、模型和结果，查看界面不需要登录、付费求解器或 PyTorch。
左侧可以切换到原来的合成数据演示；合成演示的“当期价格已知”假设不适用于真实数据比较。

## 本次实验

- 数据：AEMO 官方 NSW1 全年 105,120 条五分钟 RRP；每六条汇总成一个半小时控制块，共 17,520 条。
- 时间：固定 AEST（UTC+10），不使用悉尼夏令时。原数据的区间结束时间已转换为控制区间开始时间。
- 划分：1 月 1–7 日用于历史滞后预热；1 月 8 日至 8 月训练 DQN；9–10 月验证；11–12 月测试。
- 设备：40 MWh / 10 MW，单程效率 95%，SoC 20%–80%，每天首尾 SoC 都为 50%。
- 信息：DQN 和规则只能看到上一已结束半小时的电价；预测仅使用历史价格与日历信息。
- 滚动优化：每半小时预测到当天结束，重新求解 MILP，只执行第一个动作，再更新信息重新规划。
- 预测：直接多步 Ridge，验证集选择正则强度；另有“昨天同一时段”的季节性预测作为对照。

## 61 天测试结果

| 策略 | 模拟净运行价值（AUD） |
| --- | ---: |
| 滞后电价规则 | 210,904 |
| 真实数据 DQN，三个种子平均 | 193,235 |
| 真实数据 DQN，种子范围 | 146,751–222,268 |
| 原合成 DQN 直接迁移，三个种子平均 | 249,533 |
| Ridge 预测＋滚动优化 | 216,841 |
| 季节性预测＋滚动优化 | 110,893 |
| 完美未来信息优化上界 | 461,109 |

**滚动优化没有全面击败 DQN。** 本测试期内，它超过重新训练 DQN 的均值，但低于原合成模型的直接迁移。
所有种子、负收益日期和约束修正率都保留，不能只挑最好看的结果。
这些是历史价格上的模拟值，不是实际交易利润。

预测的完整 24 小时跨度 MAE：Ridge 49.98 AUD/MWh，季节性预测 63.90 AUD/MWh。
预测误差小与调度收益高是不同的目标。

## 复现

```powershell
python -m unittest discover -s tests -v
python -m besslab.real_market
```

重新下载官方原始月度文件：

```powershell
python -m besslab.aemo --year 2025 --region NSW1
```

重新训练预测模型和三个真实数据 DQN：

```powershell
python -m pip install -r requirements-train.txt
python -m besslab.real_market --train --episodes 160
```

## 数据和 UNSW 身份

本次数据来自 [AEMO 官方入口](https://www.aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data)，
无需 UNSW 身份。UNSW 研究生可预约[图书馆研究咨询](https://subjectguides.library.unsw.edu.au/statistics-datasets)；
[CEEM 的 NEMOSIS、Nempy 等工具](https://www.ceem.unsw.edu.au/open-source-tools)与这个方向很相关。
导师沟通时可以直接展示这个可运行项目，具体咨询预调度预测的历史版本、市场时序和可用研究数据。
这不等于已经获得商业或保密数据权限。

## 必须说明的限制

数据是最终／修订后的历史电价，不是当时逐条发布的信息档案。模型假设上一控制块的价格在下一决策时已经可用；
尚未重建真实报价、调度指令与发布延迟。NEM 实际为五分钟结算，本项目只是限制电池每半小时维持恒定功率。
未加入网络约束、FCAS、费用、资本成本和详细电池老化；单一区域、单一年份不能证明商业适用性。

详见[方法与结果](docs/REAL_MARKET.md)、[数据来源与校内资源](docs/DATA_SOURCES.md)及[数据许可和署名](DATA_LICENSE.md)。
