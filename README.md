# `train-workbench` — MI1602 模型标注、训练、评测与权重发布工作台

本仓库位于 `d:\dev\code\train-workbench`，与 `ts`（`:8765` 现场测试台）、`sanjia`（`:8768` 三方评估平台）及 `swj`（上位机）平级，专职承担热成像与动作模型的离线数据准备、PyTorch 训练、ONNX 导出、A/B 门禁验收与权重发布。

## 跨仓协作关系

- **读取实时协议与推理内核**：`d:\dev\code\ts\src\thermal_kit`（支持环境变量 `THERMAL_TS_ROOT` 覆盖）
- **读写数据、人工真值与评测报告**：`d:\dev\research\mi1602-ltc-ml`（支持环境变量 `THERMAL_RESEARCH_ROOT` 覆盖）
- **发布合格权重**：`scripts/publish_models.py` 校验体积、单文件内嵌与 ONNXRuntime 推理通过后，一键发布到 `code/ts` 并自动同步 `code/sanjia`

## 环境与常用命令（使用仓库 `.venv` Python 3.12）

```powershell
# 1. 导出预标注关键帧到 artifacts/prelabels/
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/export_prelabels.py

# 2. 训练人床分离与中心点模型 (candidate -> artifacts/models/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/train_scene.py

# 3. 训练时序动作与跌倒模型 (candidate -> artifacts/models/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/train_action.py

# 4. 运行 A/B 基准评测 (reports -> research/mi1602-ltc-ml/experiments/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/benchmark_ab.py

# 5. 校验并发布合格 ONNX 权重到 code/ts 与 code/sanjia
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/publish_models.py

# 6. 运行工具链单元测试
d:\dev\code\train-workbench\.venv\Scripts\python.exe -m unittest discover -s tests_unit -v
```

## 演进路线（第二步）
- 预留本地 Web 端口 **`:8769`**：后续将在此工作台构建浏览器端无抗锯齿掩码画笔、双人头点标注、E/F 组跌倒时间轴区间标注以及 6 项硬门禁一键验收发布界面。
