"""Training mission store and live step-by-step progress evaluation for :8769 Workbench."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from ml_train.annotation_store import list_scene_samples
from ml_train.dataset_store import assert_not_holdout, list_datasets
from ml_train.paths import (
    WORKBENCH_ROOT,
    get_action_annotations_dir,
    get_candidate_models_dir,
    get_dataset_configs_path,
    get_experiments_dir,
    get_research_root,
)

MISSION_TEMPLATES: dict[str, dict[str, Any]] = {
    "fixed_full_finetune": {
        "id": "fixed_full_finetune",
        "title": "固定款全流程微调（推荐）",
        "badge": "全流程",
        "duration_hint": "约 15~30 分钟",
        "description": "从床区标定、场景分割与头肩标注、动作时序标注，到训练双模型并通过 6 门禁对比发布。",
        "steps": [
            "select_and_roi",
            "extract_keyframes",
            "annotate_scene",
            "annotate_action",
            "train_models",
            "eval_and_publish",
        ],
    },
    "scene_separation_fix": {
        "id": "scene_separation_fix",
        "title": "人床分离与余温纠错专项",
        "badge": "场景专修",
        "duration_hint": "约 10 分钟",
        "description": "针对人床混叠、余温误检或双人头肩粘连，仅标定场景关键帧并微调 ThermalSceneNet。",
        "steps": [
            "select_and_roi",
            "extract_keyframes",
            "annotate_scene",
            "train_scene_only",
            "eval_and_publish",
        ],
    },
    "fall_action_tuning": {
        "id": "fall_action_tuning",
        "title": "跌倒与护理动作专项",
        "badge": "动作专修",
        "duration_hint": "约 10 分钟",
        "description": "在场景感知已稳定前提下，补标姿态区间与 E/F 组跌倒/护理事件点并重训 ThermalActionNet。",
        "steps": [
            "select_and_roi",
            "annotate_action",
            "train_action_only",
            "eval_and_publish",
        ],
    },
    "baseline_audit_only": {
        "id": "baseline_audit_only",
        "title": "基线摸底与 6 门禁体检",
        "badge": "只读评测",
        "duration_hint": "约 2~5 分钟",
        "description": "不改模型权重，仅核查数据体检与现有模型在全留出集上的 6 门禁基线表现。",
        "steps": [
            "baseline_dataset_check",
            "eval_baseline",
        ],
    },
}


def _missions_file(workbench_root: Path) -> Path:
    return Path(workbench_root) / "artifacts" / "missions.json"


def _load_raw_state(workbench_root: Path) -> dict[str, Any]:
    path = _missions_file(workbench_root)
    if not path.is_file():
        return {"active_mission_id": None, "missions": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"active_mission_id": None, "missions": []}
    if not isinstance(data, dict):
        return {"active_mission_id": None, "missions": []}
    return {
        "active_mission_id": data.get("active_mission_id"),
        "missions": list(data.get("missions") or []),
    }


def _save_raw_state(workbench_root: Path, state: dict[str, Any]) -> None:
    path = _missions_file(workbench_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_persisted_configs(research_root: Path) -> dict[str, Any]:
    cfg_path = get_dataset_configs_path(research_root=research_root)
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _check_published_after(created_at_utc: str, target_models_dir: Path) -> bool:
    manifest_p = target_models_dir / "model_manifest.json"
    if not manifest_p.is_file():
        return False
    try:
        mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
        pub_ts = str(mdata.get("published_at_utc") or mdata.get("updated_at_utc") or "")
        return bool(pub_ts and created_at_utc and pub_ts >= created_at_utc)
    except Exception:
        return False


def evaluate_mission(
    mission: dict[str, Any],
    *,
    research_root: Path,
    workbench_root: Path,
    job_manager: Any | None = None,
) -> dict[str, Any]:
    """Compute live step statuses, metrics, progress %, and next recommended step."""
    tpl_id = str(mission.get("template_id") or "fixed_full_finetune")
    tpl = MISSION_TEMPLATES.get(tpl_id, MISSION_TEMPLATES["fixed_full_finetune"])
    target_ds = [str(x) for x in (mission.get("target_datasets") or []) if str(x).strip()]
    scene_target = max(1, int(mission.get("scene_target_count", 10)))
    skipped = set(str(x) for x in (mission.get("skipped_steps") or []))
    exp_id = str(mission.get("exp_id") or "").strip()
    created_at = str(mission.get("created_at_utc") or "")

    persisted_cfgs = _load_persisted_configs(research_root)
    all_datasets = list_datasets(research_root=research_root)
    train_names = [d["name"] for d in all_datasets if not d["is_holdout"]]
    scope_ds = target_ds if target_ds else train_names
    first_ds = scope_ds[0] if scope_ds else (train_names[0] if train_names else "")

    scene_samples = list_scene_samples(research_root=research_root)
    scope_scene = [s for s in scene_samples if (not target_ds or s["dataset"] in target_ds)]
    extracted_cnt = len(scope_scene)
    verified_cnt = sum(1 for s in scope_scene if s.get("verified"))
    npz_cnt = sum(1 for s in scope_scene if s.get("has_features_npz"))

    action_dir = get_action_annotations_dir(research_root)
    annotated_action_ds: list[str] = []
    for ds_name in scope_ds:
        ap = action_dir / f"{ds_name}.json"
        if ap.is_file():
            try:
                adata = json.loads(ap.read_text(encoding="utf-8"))
                if adata.get("posture_segments") or adata.get("event_markers"):
                    annotated_action_ds.append(ds_name)
            except Exception:
                pass

    cand_dir = get_candidate_models_dir(workbench_root)
    cand_scene_ok = (cand_dir / "thermal_scene_v1.onnx").is_file()
    cand_action_ok = (cand_dir / "thermal_action_v1.onnx").is_file()

    active_job = job_manager.active_job() if job_manager is not None else None
    active_job_type = active_job.job_type if active_job is not None else None

    eval_path = get_experiments_dir(research_root) / exp_id / "eval_report.json" if exp_id else None
    eval_rep: dict[str, Any] | None = None
    if eval_path is not None and eval_path.is_file():
        try:
            eval_rep = json.loads(eval_path.read_text(encoding="utf-8"))
        except Exception:
            eval_rep = None

    from ml_train.paths import get_ts_root

    published_ok = _check_published_after(
        created_at,
        get_ts_root() / "src" / "thermal_kit" / "analytics" / "models",
    )

    configured_cnt = sum(1 for d in scope_ds if d in persisted_cfgs)

    def _build_step(step_id: str, idx: int) -> dict[str, Any]:
        is_skip = step_id in skipped
        meta: dict[str, Any]
        if step_id in ("select_and_roi", "baseline_dataset_check"):
            roi_done = bool(scope_ds) and configured_cnt >= len(scope_ds)
            status = "skipped" if is_skip else ("done" if roi_done else "in_progress" if configured_cnt > 0 else "pending")
            meta = {
                "title": "标定数据集床区与机位 (BedROI)" if step_id == "select_and_roi" else "数据集健康体检与床区核对",
                "why": "训练与推理前必须让每批训练录像绑定正确的 top_down/side_angled 视角和床区像素框。",
                "how": "进入「1. 数据集与床区」，逐批预览热像、划定床区矩形/多边形并点「保存数据集配置」（也可点体检扫 CRC/底噪）。",
                "status": status,
                "metric_text": f"已保存配置 {configured_cnt}/{len(scope_ds)} 批",
                "target_tab": "datasets",
                "cta_label": "去 Tab 1 标定床区",
                "can_skip": False,
                "recommended_dataset": next((d for d in scope_ds if d not in persisted_cfgs), first_ds),
            }
        elif step_id == "extract_keyframes":
            ext_done = extracted_cnt > 0
            running = active_job_type == "extract_prelabels"
            status = "skipped" if is_skip else ("in_progress" if running else ("done" if ext_done else "pending"))
            meta = {
                "title": "抽取 6 通道关键帧样本",
                "why": "生成含 6 通道时序状态特征 features.npz 的关键帧供人工快速改错，避免离线 PNG 丢失温差/余温上下文。",
                "how": "在「1. 数据集与床区」右下角设置帧数后点「抽取 6ch 关键帧去标注」（或在 Tab 4 启动批量抽帧）。",
                "status": status,
                "metric_text": f"已抽取 {extracted_cnt} 帧（含 features.npz {npz_cnt} 帧）",
                "target_tab": "datasets",
                "cta_label": "去 Tab 1 抽取关键帧",
                "can_skip": True,
                "recommended_dataset": first_ds,
            }
        elif step_id == "annotate_scene":
            sc_done = verified_cnt >= scene_target
            status = "skipped" if is_skip else ("done" if sc_done else ("in_progress" if verified_cnt > 0 else "pending"))
            meta = {
                "title": "修正场景分割掩码与双人头肩点",
                "why": "教模型严格区分 1=床(蓝) / 2=人(橙) 并学会双人中心/头部位置，根治盖被漏检、余温误报与贴身合并。",
                "how": "在「2. 场景分割与双人头肩」用画笔/多边形修正人床掩码，用 [4-7] 点选 P1/P2 中心与头部，按 Ctrl+S 核验保存。",
                "status": status,
                "metric_text": f"已核验 {verified_cnt}/{scene_target} 帧",
                "target_tab": "scene",
                "cta_label": "去 Tab 2 标注场景帧",
                "can_skip": True,
                "recommended_dataset": first_ds,
            }
        elif step_id == "annotate_action":
            act_done = len(annotated_action_ds) >= (1 if scope_ds else 1)
            status = "skipped" if is_skip else ("done" if act_done else "pending")
            meta = {
                "title": "标定动作姿态区间与跌倒/护理事件点",
                "why": "从真实 .bin 序列提取 (16, 18) 轨迹特征窗并 3× 混入动作训练，提升慢速跌倒召回与双人床边护理抗误报。",
                "how": "在「3. 动作时序与边角 SOP」选择训练集，标定起止姿态区间（坐/卧床/倒地）与 fall_impact/bed_care 事件点后保存 JSON。",
                "status": status,
                "metric_text": f"已标注 {len(annotated_action_ds)}/{len(scope_ds)} 个训练集",
                "target_tab": "action",
                "cta_label": "去 Tab 3 标定动作时序",
                "can_skip": True,
                "recommended_dataset": next((d for d in scope_ds if d not in annotated_action_ds), first_ds),
            }
        elif step_id in ("train_models", "train_scene_only", "train_action_only"):
            need_scene = step_id in ("train_models", "train_scene_only")
            need_action = step_id in ("train_models", "train_action_only")
            done = (not need_scene or cand_scene_ok) and (not need_action or cand_action_ok)
            running = active_job_type in ("train_scene", "train_action")
            status = "skipped" if is_skip else ("in_progress" if running else ("done" if done else "pending"))
            if step_id == "train_scene_only":
                cta = "去 Tab 4 训练 SceneNet"
                how = "在「4. 训练控制台」勾选加载人工场景标注并启动「训练 SceneNet」，导出至 candidate_models/。"
            elif step_id == "train_action_only":
                cta = "去 Tab 4 训练 ActionNet"
                how = "在「4. 训练控制台」勾选混合真实动作标注并启动「训练 ActionNet」，导出至 candidate_models/。"
            else:
                cta = "去 Tab 4 训练双模型"
                how = "在「4. 训练控制台」先运行「训练 SceneNet」，完成后再运行「训练 ActionNet」（导出到候选区，不影响线上）。"
            meta = {
                "title": "训练候选 ONNX 模型" if step_id == "train_models" else ("训练 SceneNet 候选权重" if step_id == "train_scene_only" else "训练 ActionNet 候选权重"),
                "why": "产出包含本轮人工修正真值、且体积与单文件规范受检的新版候选 .onnx 权重。",
                "how": how,
                "status": status,
                "metric_text": f"Scene={'OK' if cand_scene_ok else '未训练'} · Action={'OK' if cand_action_ok else '未训练'}",
                "target_tab": "train",
                "cta_label": cta,
                "can_skip": False,
                "exp_id": exp_id,
            }
        elif step_id in ("eval_and_publish", "eval_baseline"):
            auto_ok = bool(eval_rep and eval_rep.get("auto_gates_passed"))
            gates = list(eval_rep.get("gates") or []) if eval_rep else []
            human_ok = any(g.get("id") == "gate_6_human_signoff" and g.get("passed") for g in gates)
            running = active_job_type == "benchmark_ab"
            if step_id == "eval_baseline":
                done = eval_rep is not None
                status = "skipped" if is_skip else ("in_progress" if running else ("done" if done else "pending"))
                meta = {
                    "title": "运行 6 门禁 A/B 摸底评测",
                    "why": "不改模型，直接查看当前权重在所有留出测试集与 11 项压测中的 6 门禁体检与 4 列视觉对比。",
                    "how": f"在 Tab 4 填入实验 ID「{exp_id}」启动「A/B 全量评测」，完成后切到 Tab 5 查看结果。",
                    "status": status,
                    "metric_text": f"实验 {exp_id}: {'已出报告' if done else '未评测'}",
                    "target_tab": "eval" if done else "train",
                    "cta_label": "查看 Tab 5 报告" if done else "去 Tab 4 跑摸底评测",
                    "can_skip": False,
                    "exp_id": exp_id,
                }
            else:
                done = published_ok and auto_ok and human_ok
                in_prog = running or (eval_rep is not None and not done)
                status = "skipped" if is_skip else ("done" if done else ("in_progress" if in_prog else "pending"))
                meta = {
                    "title": "6 门禁 A/B 评测、人工抽检与发布",
                    "why": "在严格零样本留出集上对比 Heuristic 与候选 ML 表现，确认无泄漏与人床反转后再覆盖线上权重。",
                    "how": (
                        f"在 Tab 4 用实验 ID「{exp_id}」跑完「A/B 全量评测」→ 切到 Tab 5 检查 5 项自动门禁全绿并勾选「Gate 6 人工签字」→ 点击发布。"
                    ),
                    "status": status,
                    "metric_text": (
                        f"AutoGates={'PASS' if auto_ok else ('FAIL' if eval_rep else '未跑')} · 人工签字={'已签' if human_ok else '待签'} · 发布={'已发布' if published_ok else '未发布'}"
                    ),
                    "target_tab": "eval" if eval_rep is not None else "train",
                    "cta_label": "去 Tab 5 核验发布" if eval_rep is not None else "去 Tab 4 启动评测",
                    "can_skip": False,
                    "exp_id": exp_id,
                }
        else:
            meta = {
                "title": step_id,
                "why": "",
                "how": "",
                "status": "skipped" if is_skip else "pending",
                "metric_text": "",
                "target_tab": "datasets",
                "cta_label": "前往",
                "can_skip": True,
            }
        meta["id"] = step_id
        meta["index"] = idx + 1
        return meta

    steps = [_build_step(sid, i) for i, sid in enumerate(tpl["steps"])]
    completed = sum(1 for st in steps if st["status"] in ("done", "skipped"))
    total = max(1, len(steps))
    next_step = next((st for st in steps if st["status"] not in ("done", "skipped")), None)

    return {
        "mission_id": mission["mission_id"],
        "name": mission["name"],
        "template_id": tpl_id,
        "template_title": tpl["title"],
        "target_datasets": target_ds,
        "scene_target_count": scene_target,
        "exp_id": exp_id,
        "notes": str(mission.get("notes", "")),
        "skipped_steps": sorted(skipped),
        "created_at_utc": created_at,
        "steps": steps,
        "completed_steps": completed,
        "total_steps": len(steps),
        "progress_pct": int(round(100.0 * completed / total)),
        "next_step": next_step,
    }


def list_missions_state(
    *,
    research_root: Path | None = None,
    workbench_root: Path | None = None,
    job_manager: Any | None = None,
) -> dict[str, Any]:
    r_root = Path(research_root) if research_root is not None else get_research_root()
    w_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
    raw = _load_raw_state(w_root)
    evaluated = [
        evaluate_mission(m, research_root=r_root, workbench_root=w_root, job_manager=job_manager)
        for m in raw["missions"]
    ]
    active_id = raw.get("active_mission_id")
    active_obj = next((m for m in evaluated if m["mission_id"] == active_id), None)
    if active_obj is None and evaluated:
        active_obj = evaluated[0]
        active_id = active_obj["mission_id"]
    return {
        "templates": list(MISSION_TEMPLATES.values()),
        "missions": evaluated,
        "active_mission_id": active_id,
        "active_mission": active_obj,
    }


def create_mission(
    payload: dict[str, Any],
    *,
    research_root: Path | None = None,
    workbench_root: Path | None = None,
    job_manager: Any | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Mission payload must be a JSON object")
    r_root = Path(research_root) if research_root is not None else get_research_root()
    w_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT

    tpl_id = str(payload.get("template_id") or "fixed_full_finetune").strip()
    if tpl_id not in MISSION_TEMPLATES:
        raise ValueError(f"Unsupported mission template '{tpl_id}'")

    target_ds = [str(x).strip() for x in (payload.get("target_datasets") or []) if str(x).strip()]
    for ds_name in target_ds:
        assert_not_holdout(ds_name, research_root=r_root)

    now = datetime.now(timezone.utc)
    default_name = f"{MISSION_TEMPLATES[tpl_id]['title']} ({now.strftime('%m%d-%H%M')})"
    name = str(payload.get("name") or "").strip() or default_name
    exp_id = str(payload.get("exp_id") or "").strip() or f"exp_{tpl_id[:10]}_{now.strftime('%Y%m%d_%H%M%S')}"
    mission_id = f"ms_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    scene_target_count = max(1, min(200, int(payload.get("scene_target_count", 10))))

    record = {
        "mission_id": mission_id,
        "name": name,
        "template_id": tpl_id,
        "target_datasets": target_ds,
        "scene_target_count": scene_target_count,
        "exp_id": exp_id,
        "notes": str(payload.get("notes", "")),
        "skipped_steps": [],
        "created_at_utc": now.isoformat(),
    }
    raw = _load_raw_state(w_root)
    raw["missions"].insert(0, record)
    raw["active_mission_id"] = mission_id
    _save_raw_state(w_root, raw)
    return evaluate_mission(record, research_root=r_root, workbench_root=w_root, job_manager=job_manager)


def activate_mission(
    mission_id: str,
    *,
    research_root: Path | None = None,
    workbench_root: Path | None = None,
    job_manager: Any | None = None,
) -> dict[str, Any]:
    r_root = Path(research_root) if research_root is not None else get_research_root()
    w_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
    raw = _load_raw_state(w_root)
    target = next((m for m in raw["missions"] if m["mission_id"] == mission_id), None)
    if target is None:
        raise FileNotFoundError(f"Mission '{mission_id}' not found")
    raw["active_mission_id"] = mission_id
    _save_raw_state(w_root, raw)
    return evaluate_mission(target, research_root=r_root, workbench_root=w_root, job_manager=job_manager)


def update_mission(
    mission_id: str,
    payload: dict[str, Any],
    *,
    research_root: Path | None = None,
    workbench_root: Path | None = None,
    job_manager: Any | None = None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Patch payload must be a JSON object")
    r_root = Path(research_root) if research_root is not None else get_research_root()
    w_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
    raw = _load_raw_state(w_root)
    target = next((m for m in raw["missions"] if m["mission_id"] == mission_id), None)
    if target is None:
        raise FileNotFoundError(f"Mission '{mission_id}' not found")

    if "target_datasets" in payload:
        ds_list = [str(x).strip() for x in (payload["target_datasets"] or []) if str(x).strip()]
        for ds_name in ds_list:
            assert_not_holdout(ds_name, research_root=r_root)
        target["target_datasets"] = ds_list
    if "name" in payload and str(payload["name"]).strip():
        target["name"] = str(payload["name"]).strip()
    if "notes" in payload:
        target["notes"] = str(payload["notes"])
    if "scene_target_count" in payload:
        target["scene_target_count"] = max(1, min(200, int(payload["scene_target_count"])))
    if "skipped_steps" in payload:
        target["skipped_steps"] = [str(x) for x in (payload["skipped_steps"] or [])]

    _save_raw_state(w_root, raw)
    return evaluate_mission(target, research_root=r_root, workbench_root=w_root, job_manager=job_manager)


def delete_mission(
    mission_id: str,
    *,
    workbench_root: Path | None = None,
) -> dict[str, Any]:
    w_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
    raw = _load_raw_state(w_root)
    before = len(raw["missions"])
    raw["missions"] = [m for m in raw["missions"] if m["mission_id"] != mission_id]
    if len(raw["missions"]) == before:
        raise FileNotFoundError(f"Mission '{mission_id}' not found")
    if raw.get("active_mission_id") == mission_id:
        raw["active_mission_id"] = raw["missions"][0]["mission_id"] if raw["missions"] else None
    _save_raw_state(w_root, raw)
    return {"deleted": mission_id, "active_mission_id": raw["active_mission_id"]}
