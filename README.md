# `train-workbench` — MI1602 模型标注、训练、评测与权重发布工作台

本仓库位于 `d:\dev\code\train-workbench`，与 `ts`（`:8765` 现场测试台）、`sanjia`（`:8768` 三方评估平台）及 `swj`（上位机）平级，专职承担热成像与动作模型的离线数据准备、PyTorch 训练、ONNX 导出、A/B 门禁验收与权重发布。

## 跨仓协作关系

- **读取实时协议与推理内核**：`d:\dev\code\ts\src\thermal_kit`（支持环境变量 `THERMAL_TS_ROOT` 覆盖）
- **读写数据、人工真值与评测报告**：`d:\dev\research\mi1602-ltc-ml`（支持环境变量 `THERMAL_RESEARCH_ROOT` 覆盖）
- **发布合格权重**：`scripts/publish_models.py` 校验体积、单文件内嵌与 ONNXRuntime 推理通过后，一键发布到 `code/ts` 并自动同步 `code/sanjia`

## 启动本地训练与标注工作台 (`http://127.0.0.1:8769`)

```powershell
# 一键启动 5 页签 Web 工作台（默认仅绑定 127.0.0.1:8769，零前端构建依赖）
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/run_workbench.py --open-browser
```

工作台包含 5 个核心页签，并与命令行训练流水线共享同一套隔离校验与数据契约：
1. **数据集与床区 (BedROI)**：自动发现 `train_batches/` 与只读隔离的 `holdout_eval/`，支持 CRC/底噪/丢帧体检，并在 `160x120` 像素坐标系划定矩形/多边形床区与安装模式持久化至 `research/datasets/dataset_configs.json`。
2. **场景分割与双人头肩**：按状态时序抽取带 6 通道 `features.npz` 的关键帧，提供 4× 锐利像素画布（`0=背景 / 1=床 / 2=人`）与双人中心/头部点位标定，直接驱动 `ThermalSceneNet` 的 6 通道特征与 Voronoi 头肩关键点联合监督。
3. **动作时序与边角 SOP**：支持轨迹扫描、姿态区间（`STANDING/SITTING/LYING_IN_BED/LYING_FLOOR`）与事件点（`fall_impact/fall_down/bed_care`）标注，训练时自动抽取 `(16, 18)` 真实轨迹窗并 3× 混入训练。
4. **训练控制台**：单并发后台调度关键帧抽取、`train_scene.py`、`train_action.py` 与 `benchmark_ab.py`，支持日志实时滚动与安全取消。
5. **A/B 评测与门禁发布**：自动汇总 5 项自动硬门禁 + `Gate 6` 人工目视抽检签字，未全数通过前锁定发布至 `code/ts` 与 `code/sanjia` 的入口。

## 环境与常用命令行（使用仓库 `.venv` Python 3.12）

```powershell
# 1. 导出预标注关键帧 (含 6ch features.npz -> artifacts/prelabels/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/export_prelabels.py

# 2. 训练场景分割与双人头肩模型 (candidate -> artifacts/candidate_models/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe src/ml_train/train_scene.py --real-annotations d:/dev/research/mi1602-ltc-ml/datasets/annotations/scene --out-model artifacts/candidate_models/thermal_scene_v1.onnx --manifest artifacts/candidate_models/model_manifest.json

# 3. 训练时序动作与跌倒模型 (混合真实动作 JSON -> artifacts/candidate_models/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe src/ml_train/train_action.py --real-annotations d:/dev/research/mi1602-ltc-ml/datasets/annotations/actions --out-model artifacts/candidate_models/thermal_action_v1.onnx --manifest artifacts/candidate_models/model_manifest.json

# 4. 运行 6 门禁 A/B 基准评测 (自动发现全部 holdout_eval/ -> research/experiments/<exp-id>/)
d:\dev\code\train-workbench\.venv\Scripts\python.exe src/ml_train/benchmark_ab.py --models-dir artifacts/candidate_models --exp-id exp_manual_eval

# 5. 校验并发布合格 ONNX 权重到 code/ts 与 code/sanjia
d:\dev\code\train-workbench\.venv\Scripts\python.exe scripts/publish_models.py --src-models-dir artifacts/candidate_models

# 6. 运行工具链与 Web API 全量单元测试
d:\dev\code\train-workbench\.venv\Scripts\python.exe -m unittest discover -s tests_unit -v
```
