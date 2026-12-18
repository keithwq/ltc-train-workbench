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
        "title": "全面微调升级（推荐）",
        "badge": "完整跟练",
        "duration_hint": "约 15~30 分钟",
        "description": "教练带你从头走到尾：框定床位 → 涂抹人床 → 标记动作 → 一键训练 → 考试上线，适合新房间或首次优化。",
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
        "title": "只修“人床分不清 / 余温误报”",
        "badge": "画面纠错",
        "duration_hint": "约 10 分钟",
        "description": "适合盖被子漏检、离开后余温被当成人、或两人靠太近粘在一起，只改画面并轻量训练。",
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
        "title": "只修“跌倒漏报 / 护理误报”",
        "badge": "动作加强",
        "duration_hint": "约 10 分钟",
        "description": "人床已经分得很准，专门补充坐/卧/倒地与床边照护标记，强化跌倒识别。",
        "steps": [
            "select_and_roi",
            "annotate_action",
            "train_action_only",
            "eval_and_publish",
        ],
    },
    "baseline_audit_only": {
        "id": "baseline_audit_only",
        "title": "先摸个底（只做体检，不改模型）",
        "badge": "安全体检",
        "duration_hint": "约 2~5 分钟",
        "description": "完全不动线上模型，只看当前模型在锁定考试集上的真实表现与对比图。",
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
                "title": "摆机位、录素材并框出床的位置" if step_id == "select_and_roi" else "核对录像健康与床位",
                "why": "先按标准确认设备摆放位置（或记录偏差）、按 5 场剧本录好素材，再框出床位，后续训练才会准。",
                "how": "进入「1. 摆机与录框」，依次确认摆机位置、完成 5 场素材录制并保存床位。",
                "status": status,
                "metric_text": f"已保存床位 {configured_cnt} / {len(scope_ds)} 批",
                "target_tab": "datasets",
                "cta_label": "去第 1 步摆机与录框",
                "can_skip": False,
                "recommended_dataset": next((d for d in scope_ds if d not in persisted_cfgs), first_ds),
            }
        elif step_id == "extract_keyframes":
            ext_done = extracted_cnt > 0
            running = active_job_type == "extract_prelabels"
            status = "skipped" if is_skip else ("in_progress" if running else ("done" if ext_done else "pending"))
            meta = {
                "title": "自动挑出关键画面",
                "why": "系统自动挑选最有代表性的画面，你只需要改极少数几张，不用一帧帧看。",
                "how": "在「1. 框定床位」左下角点击「自动挑关键画面，去涂抹」即可。",
                "status": status,
                "metric_text": f"已挑出 {extracted_cnt} 张待看画面",
                "target_tab": "datasets",
                "cta_label": "去挑关键画面",
                "can_skip": True,
                "recommended_dataset": first_ds,
            }
        elif step_id == "annotate_scene":
            sc_done = verified_cnt >= scene_target
            status = "skipped" if is_skip else ("done" if sc_done else ("in_progress" if verified_cnt > 0 else "pending"))
            meta = {
                "title": "涂抹修正“床”和“人”",
                "why": "用画笔把床涂蓝、把人涂橙，就能直接教会模型不再把被子或余温认错。",
                "how": "在「2. 涂抹人床」选好颜色轻轻涂改，确认无误点右上角「保存并标记完成」。",
                "status": status,
                "metric_text": f"已核验 {verified_cnt} / {scene_target} 张",
                "target_tab": "scene",
                "cta_label": "去涂抹人床",
                "can_skip": True,
                "recommended_dataset": first_ds,
            }
        elif step_id == "annotate_action":
            act_done = len(annotated_action_ds) >= (1 if scope_ds else 1)
            status = "skipped" if is_skip else ("done" if act_done else "pending")
            meta = {
                "title": "标记姿势与摔倒/护理时刻",
                "why": "标出站、坐、躺、倒地的起止时间，帮模型区分真摔倒与护工弯腰照护。",
                "how": "在「3. 标记动作」拖动进度条，添加姿势区间或事件标记，最后点「保存本段录像的动作标注」。",
                "status": status,
                "metric_text": f"已标完 {len(annotated_action_ds)} / {len(scope_ds)} 批录像",
                "target_tab": "action",
                "cta_label": "去标记动作",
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
                cta = "去训练识人识床"
                how = "在「4. 一键训练」点击第 1 步「开始训练（识人识床）」，默认参数已调好，无需修改。"
                title = "训练“识人识床”新模型"
            elif step_id == "train_action_only":
                cta = "去训练动作跌倒"
                how = "在「4. 一键训练」点击第 2 步「开始训练（动作跌倒）」，默认参数已调好，无需修改。"
                title = "训练“动作与跌倒”新模型"
            else:
                cta = "去一键训练"
                how = "在「4. 一键训练」按顺序点击训练按钮，默认参数已调好，无需修改。"
                title = "开始训练新模型"
            meta = {
                "title": title,
                "why": "新模型只生成在本地测试区，绝不会覆盖线上正在运行的设备，放心点。",
                "how": how,
                "status": status,
                "metric_text": f"识人识床：{'已就绪' if cand_scene_ok else '待训练'} · 动作跌倒：{'已就绪' if cand_action_ok else '待训练'}",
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
                    "title": "发起基线考试体检",
                    "why": "完全不改现有模型，只用自动锁定的考试录像做一次公平摸底体检，并生成效果对比图。",
                    "how": "在「4. 一键训练」点「开始全面考试评测」，跑完后去「5. 考试与上线」看对比图。",
                    "status": status,
                    "metric_text": f"考试编号 {exp_id}: {'已出成绩单' if done else '尚未体检'}",
                    "target_tab": "eval" if done else "train",
                    "cta_label": "去查看成绩单" if done else "去发起摸底体检",
                    "can_skip": False,
                    "exp_id": exp_id,
                }
            else:
                done = published_ok and auto_ok and human_ok
                in_prog = running or (eval_rep is not None and not done)
                status = "skipped" if is_skip else ("done" if done else ("in_progress" if in_prog else "pending"))
                auto_label = "通过" if auto_ok else ("未通过" if eval_rep else "待运行")
                meta = {
                    "title": "全面考试验收与正式上线",
                    "why": "用系统自动锁定的考试录像做公平对比，5 项自动体检全绿且你肉眼看图无误后才会解锁上线。",
                    "how": (
                        "先在「4. 一键训练」点「开始全面考试评测」，跑完去「5. 考试与上线」看对比图并勾选确认发布。"
                    ),
                    "status": status,
                    "metric_text": (
                        f"自动体检：{auto_label} · 肉眼复核：{'已确认' if human_ok else '待确认'} · 上线：{'已发布' if published_ok else '未发布'}"
                    ),
                    "target_tab": "eval" if eval_rep is not None else "train",
                    "cta_label": "去查看考试并上线" if eval_rep is not None else "去发起全面考试",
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
