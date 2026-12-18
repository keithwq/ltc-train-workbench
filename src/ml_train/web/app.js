(function () {
  "use strict";

  var W = 160;
  var H = 120;
  var SCALE = 4;

  var state = {
    datasets: [],
    selectedDataset: null,
    dsFrameIdx: 0,
    dsFrameTotal: 0,
    dsImage: null,
    roiMode: "rect",
    roiDraftRect: null,
    roiPoly: [],
    dragStart: null,

    sceneSamples: [],
    currentSample: null,
    maskBytes: null,
    undoStack: [],
    instances: [],
    brushCls: 1,
    brushTool: "brush",
    brushRadius: 4,
    maskAlpha: 0.5,
    polyVerts: [],
    rectStart: null,
    isPainting: false,
    hoverPt: null,

    actionDataset: null,
    actionData: null,
    actionFrameIdx: 0,
    actionFrameTotal: 0,
    actionImage: null,
    actionPlayTimer: null,

    activeJobId: null,
    lastLogLine: 0,
    jobPollTimer: null,

    experiments: [],
    currentReport: null,

    missionTemplates: [],
    missions: [],
    activeMission: null,
    selectedTemplateId: "fixed_full_finetune",
    showCreateMission: false,
    currentTab: "mission"
  };

  function byId(id) {
    return document.getElementById(id);
  }

  function toast(msg, isErr) {
    var el = byId("toast-bar");
    el.textContent = String(msg);
    el.className = isErr ? "toast err" : "toast";
    clearTimeout(el._t);
    el._t = setTimeout(function () {
      el.className = "toast hidden";
    }, 3600);
  }

  function apiJson(url, opts) {
    return fetch(url, opts || {}).then(function (res) {
      return res.json().then(function (data) {
        if (!res.ok || data.ok === false) {
          throw new Error(data.error || ("HTTP " + res.status));
        }
        return data;
      });
    });
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function canvasToSensor(evt, canvas) {
    var r = canvas.getBoundingClientRect();
    var sx = Math.floor(((evt.clientX - r.left) / r.width) * W);
    var sy = Math.floor(((evt.clientY - r.top) / r.height) * H);
    return { x: clamp(sx, 0, W - 1), y: clamp(sy, 0, H - 1) };
  }

  // ---------------- NAVIGATION ----------------
  function initTabs() {
    var btns = document.querySelectorAll(".tab-btn");
    btns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        activateTab(btn.getAttribute("data-tab"));
      });
    });
  }

  function activateTab(name) {
    state.currentTab = name;
    document.querySelectorAll(".tab-btn").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-tab") === name);
    });
    document.querySelectorAll(".tab-panel").forEach(function (p) {
      p.classList.toggle("active", p.id === "tab-" + name);
    });
    renderMissionBanner();
    if (name === "mission") {
      loadMissions();
    } else if (name === "scene") {
      loadSceneSamplesList();
    } else if (name === "eval") {
      loadExperiments();
    } else if (name === "train") {
      loadJobs();
    }
  }

  // ---------------- TAB 0: MISSIONS & GUIDED WORKFLOW ----------------
  function loadMissions() {
    return apiJson("api/missions").then(function (d) {
      state.missionTemplates = d.templates || [];
      state.missions = d.missions || [];
      state.activeMission = d.active_mission || null;
      renderMissionSidebar();
      renderMissionMain();
      renderMissionBanner();
    }).catch(function () {});
  }

  function renderMissionSidebar() {
    var box = byId("mission-list");
    if (!box) return;
    box.innerHTML = "";
    if (!state.missions.length) {
      box.innerHTML = "<div class='muted' style='padding:8px'>暂无任务，请先在右侧选模板新建一个训练任务。</div>";
      return;
    }
    state.missions.forEach(function (ms) {
      var isAct = state.activeMission && state.activeMission.mission_id === ms.mission_id;
      var el = document.createElement("div");
      el.className = "list-item" + (isAct ? " active" : "");
      el.innerHTML =
        "<div><div><strong>" + ms.name + "</strong></div>" +
        "<div class='muted mono'>" + ms.completed_steps + "/" + ms.total_steps + " 步 (" + ms.progress_pct + "%)</div></div>" +
        "<span class='badge " + (ms.progress_pct >= 100 ? "badge-ok" : "badge-warn") + "'>" + ms.progress_pct + "%</span>";
      el.addEventListener("click", function () {
        state.showCreateMission = false;
        apiJson("api/missions/" + encodeURIComponent(ms.mission_id) + "/activate", { method: "POST" })
          .then(function () { loadMissions(); })
          .catch(function (e) { toast(e.message, true); });
      });
      box.appendChild(el);
    });
  }

  function renderTemplatePicker() {
    var grid = byId("mission-template-grid");
    if (!grid) return;
    grid.innerHTML = "";
    state.missionTemplates.forEach(function (tpl) {
      var card = document.createElement("div");
      card.className = "template-card" + (state.selectedTemplateId === tpl.id ? " active" : "");
      card.innerHTML =
        "<div class='template-card-head'><strong>" + tpl.title + "</strong><span class='badge badge-ok'>" + tpl.badge + "</span></div>" +
        "<div class='muted'>" + tpl.description + "</div>" +
        "<div class='mono muted' style='margin-top:6px'>步骤数: " + tpl.steps.length + " · " + tpl.duration_hint + "</div>";
      card.addEventListener("click", function () {
        state.selectedTemplateId = tpl.id;
        renderTemplatePicker();
      });
      grid.appendChild(card);
    });

    var dsBox = byId("ms-new-datasets");
    if (!dsBox) return;
    dsBox.innerHTML = "";
    state.datasets.forEach(function (ds) {
      if (ds.is_holdout) return;
      var lbl = document.createElement("label");
      lbl.className = "ds-check-pill";
      var cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = ds.name;
      cb.checked = true;
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(ds.name + " (" + ds.frame_count + "帧)"));
      dsBox.appendChild(lbl);
    });
  }

  function jumpToGuidedStep(step) {
    if (!step) return;
    if (step.recommended_dataset) {
      if (step.target_tab === "datasets") {
        selectDataset(step.recommended_dataset);
      } else if (step.target_tab === "action") {
        var actSel = byId("action-ds-select");
        if (actSel) {
          actSel.value = step.recommended_dataset;
          loadActionForDataset(step.recommended_dataset);
        }
      } else if (step.target_tab === "scene") {
        var scSel = byId("scene-filter-ds");
        if (scSel) scSel.value = step.recommended_dataset;
      }
    }
    if (step.exp_id) {
      var expIn = byId("job-bench-exp");
      if (expIn && !expIn.value.trim()) expIn.value = step.exp_id;
    }
    activateTab(step.target_tab || "datasets");
    toast("已引导至：" + step.title);
  }

  function toggleSkipStep(stepId, shouldSkip) {
    var ms = state.activeMission;
    if (!ms) return;
    var cur = (ms.skipped_steps || []).slice();
    var idx = cur.indexOf(stepId);
    if (shouldSkip && idx < 0) cur.push(stepId);
    if (!shouldSkip && idx >= 0) cur.splice(idx, 1);
    apiJson("api/missions/" + encodeURIComponent(ms.mission_id), {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skipped_steps: cur })
    }).then(function () {
      toast(shouldSkip ? "已本轮跳过该步骤" : "已恢复该步骤");
      loadMissions();
    }).catch(function (e) { toast(e.message, true); });
  }

  function renderMissionMain() {
    var wiz = byId("mission-wizard-card");
    var det = byId("mission-detail-card");
    if (!wiz || !det) return;

    var showWizard = state.showCreateMission || !state.activeMission;
    wiz.classList.toggle("hidden", !showWizard);
    det.classList.toggle("hidden", showWizard);
    byId("btn-cancel-new-mission").classList.toggle("hidden", !state.activeMission);
    if (showWizard) {
      renderTemplatePicker();
      return;
    }

    var ms = state.activeMission;
    byId("ms-detail-title").textContent = ms.name + " [" + ms.progress_pct + "%]";
    byId("ms-detail-meta").textContent =
      "模板: " + ms.template_title + " · 绑定训练集: " +
      (ms.target_datasets && ms.target_datasets.length ? ms.target_datasets.join(", ") : "全部非留出训练集") +
      " · 实验 ID: " + ms.exp_id;
    byId("btn-ms-delete").classList.remove("hidden");
    byId("ms-progress-fill").style.width = ms.progress_pct + "%";

    var spot = byId("ms-spotlight");
    spot.classList.remove("hidden");
    if (ms.next_step) {
      spot.classList.remove("done");
      byId("ms-spot-badge").textContent = "当前建议第 " + ms.next_step.index + "/" + ms.total_steps + " 步";
      byId("ms-spot-title").textContent = ms.next_step.title;
      byId("ms-spot-why").textContent = "为什么做：" + ms.next_step.why;
      byId("ms-spot-how").textContent = "怎么操作：" + ms.next_step.how;
      byId("ms-spot-metric").textContent = "当前实时进度：" + ms.next_step.metric_text;
      var goBtn = byId("btn-spot-go");
      goBtn.textContent = ms.next_step.cta_label + " ->";
      goBtn.onclick = function () { jumpToGuidedStep(ms.next_step); };
    } else {
      spot.classList.add("done");
      byId("ms-spot-badge").textContent = "任务闭环完成";
      byId("ms-spot-title").textContent = "本训练任务全流程已达成!";
      byId("ms-spot-why").textContent = "所有步骤已完成或按需跳过。你可以新建下一轮训练任务，或在 Tab 5 复核实验。";
      byId("ms-spot-how").textContent = "";
      byId("ms-spot-metric").textContent = "总进度 " + ms.completed_steps + "/" + ms.total_steps + " 步 (100%)";
      var doneBtn = byId("btn-spot-go");
      doneBtn.textContent = "+ 开启新一轮任务";
      doneBtn.onclick = function () {
        state.showCreateMission = true;
        renderMissionMain();
      };
    }

    var stepper = byId("mission-stepper");
    stepper.innerHTML = "";
    (ms.steps || []).forEach(function (st) {
      var card = document.createElement("div");
      card.className = "step-card " + st.status;
      var statusLabel = st.status === "done"
        ? "已完成"
        : (st.status === "in_progress" ? "进行中" : (st.status === "skipped" ? "已跳过" : "待开始"));
      var leftHtml =
        "<div style='flex:1; min-width:260px'>" +
        "<div class='step-title-row'><span class='step-num'>" + st.index + "</span><strong>" + st.title + "</strong>" +
        "<span class='badge " + (st.status === "done" ? "badge-ok" : "badge-warn") + "'>" + statusLabel + "</span>" +
        "<span class='mono muted'>" + st.metric_text + "</span></div>" +
        "<div class='muted' style='margin-top:4px'>" + st.why + "</div>" +
        "<div style='margin-top:2px; font-size:12px'>" + st.how + "</div>" +
        "</div>";
      var rightDiv = document.createElement("div");
      rightDiv.className = "btn-row";
      var goB = document.createElement("button");
      goB.className = "btn btn-sm " + (ms.next_step && ms.next_step.id === st.id ? "btn-primary" : "");
      goB.textContent = st.cta_label;
      goB.addEventListener("click", function () { jumpToGuidedStep(st); });
      rightDiv.appendChild(goB);
      if (st.can_skip && st.status !== "done") {
        var skB = document.createElement("button");
        skB.className = "btn btn-sm";
        skB.textContent = st.status === "skipped" ? "恢复此步" : "本轮跳过";
        skB.addEventListener("click", function () { toggleSkipStep(st.id, st.status !== "skipped"); });
        rightDiv.appendChild(skB);
      }
      card.innerHTML = leftHtml;
      card.appendChild(rightDiv);
      stepper.appendChild(card);
    });
  }

  function renderMissionBanner() {
    var bar = byId("mission-guide-bar");
    if (!bar) return;
    var ms = state.activeMission;
    if (!ms || state.currentTab === "mission") {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    var next = ms.next_step;
    byId("guide-bar-title").textContent =
      "当前任务：" + ms.name + "（进度 " + ms.completed_steps + "/" + ms.total_steps + " 步 · " + ms.progress_pct + "%）";
    byId("guide-bar-sub").textContent = next
      ? ("第 " + next.index + " 步「" + next.title + "」：" + next.how + " [" + next.metric_text + "]")
      : "当前任务全部步骤已完成！可返回任务向导开启新任务。";
    var nextBtn = byId("btn-guide-next");
    if (next) {
      nextBtn.classList.remove("hidden");
      nextBtn.textContent = next.cta_label + " ->";
    } else {
      nextBtn.classList.add("hidden");
    }
  }

  function initMissionEvents() {
    byId("btn-open-new-mission").addEventListener("click", function () {
      state.showCreateMission = true;
      renderMissionMain();
    });
    byId("btn-cancel-new-mission").addEventListener("click", function () {
      state.showCreateMission = false;
      renderMissionMain();
    });
    byId("btn-ms-refresh").addEventListener("click", loadMissions);
    byId("btn-guide-refresh").addEventListener("click", loadMissions);
    byId("btn-guide-home").addEventListener("click", function () { activateTab("mission"); });
    byId("btn-guide-next").addEventListener("click", function () {
      if (state.activeMission && state.activeMission.next_step) {
        jumpToGuidedStep(state.activeMission.next_step);
      }
    });
    byId("btn-ms-delete").addEventListener("click", function () {
      if (!state.activeMission) return;
      apiJson("api/missions/" + encodeURIComponent(state.activeMission.mission_id), { method: "DELETE" })
        .then(function () {
          toast("已删除训练任务");
          loadMissions();
        }).catch(function (e) { toast(e.message, true); });
    });
    byId("btn-create-mission").addEventListener("click", function () {
      var dsChecks = document.querySelectorAll("#ms-new-datasets input[type='checkbox']:checked");
      var chosen = [];
      dsChecks.forEach(function (c) { chosen.push(c.value); });
      if (!chosen.length) {
        toast("请至少勾选 1 个训练数据批次", true);
        return;
      }
      apiJson("api/missions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          template_id: state.selectedTemplateId,
          name: byId("ms-new-name").value.trim(),
          target_datasets: chosen,
          scene_target_count: parseInt(byId("ms-new-scene-target").value, 10) || 10
        })
      }).then(function () {
        state.showCreateMission = false;
        byId("ms-new-name").value = "";
        toast("训练任务已创建，按右侧建议开始下一步吧！");
        loadMissions();
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  function loadOverview() {
    apiJson("api/overview").then(function (d) {
      byId("pill-datasets").textContent =
        "训练批 " + d.datasets.train_count + " / 留出集 " + d.datasets.holdout_count + " (" + d.datasets.total_frames + " 帧)";
      byId("pill-scene").textContent =
        "场景核验 " + d.annotations.scene_verified + "/" + d.annotations.scene_total + " (npz " + d.annotations.scene_with_npz + ")";
      byId("pill-action").textContent =
        "动作时序 " + d.annotations.action_datasets.length + " 批";
      if (d.active_job) {
        byId("pill-job").textContent = "运行中: " + d.active_job.job_type;
        if (!state.activeJobId) {
          watchJob(d.active_job.job_id);
        }
      } else {
        byId("pill-job").textContent = "空闲";
      }
    }).catch(function () {});
  }

  // ---------------- TAB 1: DATASETS & BEDROI ----------------
  function loadDatasets() {
    return apiJson("api/datasets").then(function (d) {
      state.datasets = d.datasets || [];
      renderDatasetList();
      populateDatasetSelects();
      if (!state.selectedDataset && state.datasets.length) {
        selectDataset(state.datasets[0].name);
      }
      renderTemplatePicker();
    }).catch(function (e) { toast(e.message, true); });
  }

  function renderDatasetList() {
    var box = byId("dataset-list");
    box.innerHTML = "";
    state.datasets.forEach(function (ds) {
      var item = document.createElement("div");
      item.className = "list-item" + (state.selectedDataset === ds.name ? " active" : "");
      var badgeCls = ds.is_holdout ? "badge badge-holdout" : "badge badge-train";
      var badgeTxt = ds.is_holdout ? "HOLDOUT" : "TRAIN";
      item.innerHTML =
        "<div><div><strong>" + ds.name + "</strong></div>" +
        "<div class='muted mono'>" + ds.frame_count + " 帧 · " + ds.config.mount_mode + "</div></div>" +
        "<span class='" + badgeCls + "'>" + badgeTxt + "</span>";
      item.addEventListener("click", function () { selectDataset(ds.name); });
      box.appendChild(item);
    });
  }

  function populateDatasetSelects() {
    var sceneSel = byId("scene-filter-ds");
    var actSel = byId("action-ds-select");
    var prevS = sceneSel.value;
    var prevA = actSel.value;
    sceneSel.innerHTML = "<option value=''>全部训练集</option>";
    actSel.innerHTML = "";
    state.datasets.forEach(function (ds) {
      if (ds.is_holdout) return;
      var o1 = document.createElement("option");
      o1.value = ds.name;
      o1.textContent = ds.name;
      sceneSel.appendChild(o1);

      var o2 = document.createElement("option");
      o2.value = ds.name;
      o2.textContent = ds.name + " (" + ds.frame_count + "帧)";
      actSel.appendChild(o2);
    });
    if (prevS) sceneSel.value = prevS;
    if (prevA) {
      actSel.value = prevA;
    } else if (actSel.options.length) {
      loadActionForDataset(actSel.value);
    }
  }

  function getDatasetObj(name) {
    for (var i = 0; i < state.datasets.length; i++) {
      if (state.datasets[i].name === name) return state.datasets[i];
    }
    return null;
  }

  function selectDataset(name) {
    state.selectedDataset = name;
    renderDatasetList();
    var ds = getDatasetObj(name);
    if (!ds) return;

    byId("cfg-ds-name").textContent = name;
    byId("holdout-banner").classList.toggle("hidden", !ds.is_holdout);
    byId("btn-save-config").disabled = ds.is_holdout;
    byId("btn-extract-keyframes").disabled = ds.is_holdout;

    byId("cfg-mount-mode").value = ds.config.mount_mode || "top_down";
    byId("cfg-device-profile").value = ds.config.device_profile || "fixed_dual_modal";
    byId("cfg-notes").value = ds.config.notes || "";

    var roi = ds.config.bed_roi;
    byId("cfg-roi-enabled").checked = Boolean(roi);
    if (roi && roi.polygon && roi.polygon.length >= 3) {
      state.roiPoly = roi.polygon.map(function (p) { return [p[0], p[1]]; });
      state.roiDraftRect = [roi.x0, roi.y0, roi.x1, roi.y1];
    } else if (roi) {
      state.roiPoly = [];
      state.roiDraftRect = [roi.x0, roi.y0, roi.x1, roi.y1];
    } else {
      state.roiPoly = [];
      state.roiDraftRect = null;
    }
    updateRoiSummary();
    state.dsFrameIdx = 0;
    loadDatasetFrame(0);
  }

  function updateRoiSummary() {
    if (!byId("cfg-roi-enabled").checked) {
      byId("cfg-roi-summary").value = "已禁用 (无床区先验)";
    } else if (state.roiPoly.length >= 3) {
      byId("cfg-roi-summary").value = "多边形 (" + state.roiPoly.length + "点): " + JSON.stringify(state.roiPoly);
    } else if (state.roiDraftRect) {
      byId("cfg-roi-summary").value = "矩形: [" + state.roiDraftRect.join(", ") + "]";
    } else {
      byId("cfg-roi-summary").value = "未划定床区";
    }
    drawDsCanvas();
  }

  function loadDatasetFrame(idx) {
    if (!state.selectedDataset) return;
    apiJson("api/datasets/" + encodeURIComponent(state.selectedDataset) + "/frame?idx=" + idx)
      .then(function (d) {
        var fr = d.frame;
        state.dsFrameIdx = fr.frame_idx;
        state.dsFrameTotal = fr.total_frames;
        var sl = byId("ds-frame-slider");
        sl.max = Math.max(0, fr.total_frames - 1);
        sl.value = fr.frame_idx;
        byId("ds-frame-info").textContent =
          "帧 " + fr.frame_idx + "/" + fr.total_frames + " · " + fr.min_c + "~" + fr.max_c + "°C";
        var img = new Image();
        img.onload = function () {
          state.dsImage = img;
          drawDsCanvas();
        };
        img.src = fr.image_base64;
      }).catch(function (e) { toast(e.message, true); });
  }

  function drawDsCanvas() {
    var cv = byId("ds-canvas");
    var ctx = cv.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#05070b";
    ctx.fillRect(0, 0, cv.width, cv.height);
    if (state.dsImage) {
      ctx.drawImage(state.dsImage, 0, 0, cv.width, cv.height);
    }
    if (!byId("cfg-roi-enabled").checked) return;

    ctx.lineWidth = 2;
    if (state.roiPoly.length >= 2) {
      ctx.strokeStyle = "#38bdf8";
      ctx.fillStyle = "rgba(56,189,248,0.18)";
      ctx.beginPath();
      state.roiPoly.forEach(function (pt, idx) {
        var px = pt[0] * SCALE + 2;
        var py = pt[1] * SCALE + 2;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      if (state.roiPoly.length >= 3) {
        ctx.closePath();
        ctx.fill();
      }
      ctx.stroke();
      state.roiPoly.forEach(function (pt) {
        ctx.fillStyle = "#f59e0b";
        ctx.fillRect(pt[0] * SCALE - 2, pt[1] * SCALE - 2, 6, 6);
      });
    } else if (state.roiDraftRect) {
      var r = state.roiDraftRect;
      ctx.strokeStyle = "#38bdf8";
      ctx.fillStyle = "rgba(56,189,248,0.18)";
      var x = r[0] * SCALE;
      var y = r[1] * SCALE;
      var w = (r[2] - r[0] + 1) * SCALE;
      var h = (r[3] - r[1] + 1) * SCALE;
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
    }
  }

  function initDatasetEvents() {
    byId("btn-refresh-datasets").addEventListener("click", loadDatasets);
    byId("ds-frame-slider").addEventListener("input", function (e) {
      loadDatasetFrame(parseInt(e.target.value, 10) || 0);
    });
    byId("ds-prev-frame").addEventListener("click", function () {
      loadDatasetFrame(Math.max(0, state.dsFrameIdx - 10));
    });
    byId("ds-next-frame").addEventListener("click", function () {
      loadDatasetFrame(Math.min(state.dsFrameTotal - 1, state.dsFrameIdx + 10));
    });
    byId("cfg-roi-enabled").addEventListener("change", updateRoiSummary);
    byId("btn-clear-roi-poly").addEventListener("click", function () {
      state.roiPoly = [];
      state.roiDraftRect = null;
      updateRoiSummary();
    });
    byId("btn-roi-mode-rect").addEventListener("click", function () {
      state.roiMode = "rect";
      byId("btn-roi-mode-rect").classList.add("active");
      byId("btn-roi-mode-poly").classList.remove("active");
    });
    byId("btn-roi-mode-poly").addEventListener("click", function () {
      state.roiMode = "poly";
      byId("btn-roi-mode-poly").classList.add("active");
      byId("btn-roi-mode-rect").classList.remove("active");
    });

    var cv = byId("ds-canvas");
    cv.addEventListener("mousedown", function (e) {
      var ds = getDatasetObj(state.selectedDataset);
      if (!ds || ds.is_holdout) return;
      var pt = canvasToSensor(e, cv);
      byId("cfg-roi-enabled").checked = true;
      if (state.roiMode === "poly") {
        state.roiPoly.push([pt.x, pt.y]);
        updateRoiSummary();
      } else {
        state.dragStart = pt;
        state.roiPoly = [];
      }
    });
    cv.addEventListener("mousemove", function (e) {
      if (!state.dragStart || state.roiMode !== "rect") return;
      var pt = canvasToSensor(e, cv);
      state.roiDraftRect = [
        Math.min(state.dragStart.x, pt.x),
        Math.min(state.dragStart.y, pt.y),
        Math.max(state.dragStart.x, pt.x),
        Math.max(state.dragStart.y, pt.y)
      ];
      updateRoiSummary();
    });
    window.addEventListener("mouseup", function () {
      state.dragStart = null;
    });

    byId("btn-inspect-health").addEventListener("click", function () {
      if (!state.selectedDataset) return;
      byId("ds-health-box").textContent = "正在扫描全集帧头 CRC 与热像时域噪声...";
      apiJson("api/datasets/" + encodeURIComponent(state.selectedDataset) + "/health")
        .then(function (d) {
          var h = d.health;
          byId("ds-health-box").textContent =
            "状态=" + h.status + " | 总帧=" + h.total_frames + " (抽检=" + h.sampled_frames + ")\n" +
            "CRC错误=" + h.crc_fail_count + " | 温度范围=" + h.min_c + "~" + h.max_c + "°C (中位 " + h.p50_c + "°C)\n" +
            "时域底噪=" + h.noise_c + "°C (" + h.noise_grade + ") " + (h.noise_note || "");
        }).catch(function (e) { toast(e.message, true); });
    });

    byId("btn-save-config").addEventListener("click", function () {
      if (!state.selectedDataset) return;
      var enabled = byId("cfg-roi-enabled").checked;
      var roiPayload = null;
      if (enabled) {
        if (state.roiPoly.length >= 3) {
          var xs = state.roiPoly.map(function (p) { return p[0]; });
          var ys = state.roiPoly.map(function (p) { return p[1]; });
          roiPayload = {
            x0: Math.min.apply(null, xs),
            y0: Math.min.apply(null, ys),
            x1: Math.max.apply(null, xs),
            y1: Math.max.apply(null, ys),
            polygon: state.roiPoly,
            source: "manual"
          };
        } else if (state.roiDraftRect) {
          roiPayload = {
            x0: state.roiDraftRect[0],
            y0: state.roiDraftRect[1],
            x1: state.roiDraftRect[2],
            y1: state.roiDraftRect[3],
            polygon: null,
            source: "manual"
          };
        }
      }
      apiJson("api/datasets/" + encodeURIComponent(state.selectedDataset) + "/config", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mount_mode: byId("cfg-mount-mode").value,
          device_profile: byId("cfg-device-profile").value,
          bed_roi: roiPayload,
          notes: byId("cfg-notes").value
        })
      }).then(function () {
        toast("配置已保存至 dataset_configs.json");
        loadDatasets();
        loadMissions();
      }).catch(function (e) { toast(e.message, true); });
    });

    byId("btn-extract-keyframes").addEventListener("click", function () {
      if (!state.selectedDataset) return;
      var cnt = parseInt(byId("extract-count").value, 10) || 30;
      toast("正在运行 6ch 特征抽取...");
      apiJson("api/datasets/" + encodeURIComponent(state.selectedDataset) + "/extract-keyframes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ count: cnt, strategy: "combined" })
      }).then(function (d) {
        toast("已抽取 " + d.result.extracted_count + " 帧至场景标注");
        loadOverview();
        loadMissions();
        activateTab("scene");
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  // ---------------- TAB 2: SCENE ANNOTATOR ----------------
  function loadSceneSamplesList() {
    var ds = byId("scene-filter-ds").value;
    var url = "api/scene/samples" + (ds ? "?dataset=" + encodeURIComponent(ds) : "");
    apiJson(url).then(function (d) {
      state.sceneSamples = d.samples || [];
      renderSceneSamplesList();
      if (!state.currentSample && state.sceneSamples.length) {
        openSceneSample(state.sceneSamples[0].sample_id);
      }
    }).catch(function (e) { toast(e.message, true); });
  }

  function renderSceneSamplesList() {
    var filterStatus = byId("scene-filter-status").value;
    var box = byId("scene-sample-list");
    box.innerHTML = "";
    state.sceneSamples.forEach(function (s) {
      if (filterStatus && s.status !== filterStatus) return;
      var el = document.createElement("div");
      var isCur = state.currentSample && state.currentSample.sample_id === s.sample_id;
      el.className = "list-item" + (isCur ? " active" : "");
      var badge = s.verified
        ? "<span class='badge badge-ok'>已核验</span>"
        : "<span class='badge badge-warn'>待核验</span>";
      el.innerHTML =
        "<div><div class='mono'>" + s.sample_id + "</div>" +
        "<div class='muted'>人实例=" + s.instance_count + " · " + (s.has_features_npz ? "6ch npz" : "仅PNG") + "</div></div>" +
        badge;
      el.addEventListener("click", function () { openSceneSample(s.sample_id); });
      box.appendChild(el);
    });
  }

  function decodeBase64Bytes(b64) {
    var bin = atob(b64);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function encodeBase64Bytes(u8) {
    var parts = [];
    for (var i = 0; i < u8.length; i++) parts.push(String.fromCharCode(u8[i]));
    return btoa(parts.join(""));
  }

  function openSceneSample(sampleId) {
    apiJson("api/scene/samples/" + encodeURI(sampleId)).then(function (d) {
      var s = d.sample;
      state.currentSample = s;
      state.maskBytes = decodeBase64Bytes(s.mask_base64);
      state.undoStack = [];
      state.polyVerts = [];
      state.rectStart = null;
      state.instances = (s.instances || []).map(function (it, idx) {
        return {
          id: it.id || (idx + 1),
          cx: Number(it.cx),
          cy: Number(it.cy),
          hx: Number(it.hx),
          hy: Number(it.hy),
          area: it.area || 0
        };
      });
      byId("scene-current-title").textContent = s.sample_id;
      byId("scene-current-meta").textContent =
        "数据集=" + s.dataset + " | 帧=" + (s.meta.frame_idx) + " | 特征=" + (s.has_features_npz ? "6ch features.npz" : "fallback") +
        " | 状态=" + (s.meta.verified ? "已核验" : "待核验");
      renderSceneSamplesList();
      var img = new Image();
      img.onload = function () {
        var bg = byId("scene-bg-canvas").getContext("2d");
        bg.imageSmoothingEnabled = false;
        bg.drawImage(img, 0, 0, 640, 480);
        redrawMaskLayer();
        redrawSceneUiLayer();
      };
      img.src = s.raw_vis_base64;
    }).catch(function (e) { toast(e.message, true); });
  }

  function pushUndo() {
    if (!state.maskBytes) return;
    if (state.undoStack.length >= 25) state.undoStack.shift();
    state.undoStack.push(new Uint8Array(state.maskBytes));
  }

  function redrawMaskLayer() {
    if (!state.maskBytes) return;
    var cv = byId("scene-mask-canvas");
    var ctx = cv.getContext("2d");
    var off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    var octx = off.getContext("2d");
    var imgData = octx.createImageData(W, H);
    var px = imgData.data;
    var aByte = Math.round(state.maskAlpha * 255);
    for (var i = 0; i < state.maskBytes.length; i++) {
      var v = state.maskBytes[i];
      var j = i * 4;
      if (v === 1) {
        px[j] = 45; px[j + 1] = 145; px[j + 2] = 225; px[j + 3] = aByte;
      } else if (v === 2) {
        px[j] = 245; px[j + 1] = 120; px[j + 2] = 48; px[j + 3] = aByte;
      } else {
        px[j + 3] = 0;
      }
    }
    octx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, 640, 480);
    ctx.drawImage(off, 0, 0, 640, 480);
  }

  function redrawSceneUiLayer() {
    var cv = byId("scene-ui-canvas");
    var ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, 640, 480);

    // Draw BedROI outline reference
    var roi = state.currentSample ? state.currentSample.bed_roi : null;
    if (roi) {
      ctx.strokeStyle = "rgba(56,189,248,0.6)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      if (roi.polygon && roi.polygon.length >= 3) {
        ctx.beginPath();
        roi.polygon.forEach(function (pt, idx) {
          if (idx === 0) ctx.moveTo(pt[0] * SCALE, pt[1] * SCALE);
          else ctx.lineTo(pt[0] * SCALE, pt[1] * SCALE);
        });
        ctx.closePath();
        ctx.stroke();
      } else {
        ctx.strokeRect(roi.x0 * SCALE, roi.y0 * SCALE, (roi.x1 - roi.x0 + 1) * SCALE, (roi.y1 - roi.y0 + 1) * SCALE);
      }
      ctx.setLineDash([]);
    }

    // Draw P1/P2 center + head vectors
    state.instances.forEach(function (inst, idx) {
      var col = idx === 0 ? "#22c55e" : "#eab308";
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(inst.cx * SCALE + 2, inst.cy * SCALE + 2);
      ctx.lineTo(inst.hx * SCALE + 2, inst.hy * SCALE + 2);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(inst.cx * SCALE + 2, inst.cy * SCALE + 2, 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillRect(inst.hx * SCALE - 2, inst.hy * SCALE - 2, 8, 8);
      ctx.font = "12px monospace";
      ctx.fillText("P" + (idx + 1) + "中心", inst.cx * SCALE + 10, inst.cy * SCALE);
      ctx.fillText("P" + (idx + 1) + "头", inst.hx * SCALE + 10, inst.hy * SCALE);
    });

    // Polygon preview
    if (state.polyVerts.length > 0) {
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 2;
      ctx.beginPath();
      state.polyVerts.forEach(function (pt, idx) {
        if (idx === 0) ctx.moveTo(pt[0] * SCALE + 2, pt[1] * SCALE + 2);
        else ctx.lineTo(pt[0] * SCALE + 2, pt[1] * SCALE + 2);
      });
      ctx.stroke();
    }

    // Brush hover preview
    if (state.hoverPt && state.brushTool === "brush") {
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(state.hoverPt.x * SCALE + 2, state.hoverPt.y * SCALE + 2, state.brushRadius * SCALE, 0, Math.PI * 2);
      ctx.stroke();
    }

    var instTxt = state.instances.length
      ? state.instances.map(function (it, i) {
          return "P" + (i + 1) + "(cx=" + it.cx + ",cy=" + it.cy + ",hx=" + it.hx + ",hy=" + it.hy + ")";
        }).join(" | ")
      : "暂无实例";
    byId("scene-inst-summary").textContent = "双人实例: " + instTxt + " | 多边形闭合: 双击或 Enter | Ctrl+S 保存";
  }

  function paintBrushAt(pt) {
    if (!state.maskBytes) return;
    var r = state.brushRadius;
    var r2 = r * r;
    for (var dy = -r; dy <= r; dy++) {
      for (var dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy > r2) continue;
        var nx = pt.x + dx;
        var ny = pt.y + dy;
        if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
          state.maskBytes[ny * W + nx] = state.brushCls;
        }
      }
    }
    redrawMaskLayer();
  }

  function fillRectMask(a, b) {
    if (!state.maskBytes) return;
    pushUndo();
    var x0 = Math.min(a.x, b.x);
    var x1 = Math.max(a.x, b.x);
    var y0 = Math.min(a.y, b.y);
    var y1 = Math.max(a.y, b.y);
    for (var y = y0; y <= y1; y++) {
      for (var x = x0; x <= x1; x++) {
        state.maskBytes[y * W + x] = state.brushCls;
      }
    }
    redrawMaskLayer();
  }

  function closePolyMask() {
    if (!state.maskBytes || state.polyVerts.length < 3) {
      state.polyVerts = [];
      redrawSceneUiLayer();
      return;
    }
    pushUndo();
    var verts = state.polyVerts;
    for (var py = 0; py < H; py++) {
      for (var px = 0; px < W; px++) {
        var inside = false;
        for (var i = 0, j = verts.length - 1; i < verts.length; j = i++) {
          var xi = verts[i][0], yi = verts[i][1];
          var xj = verts[j][0], yj = verts[j][1];
          if (((yi > py) !== (yj > py)) && (px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi)) {
            inside = !inside;
          }
        }
        if (inside) state.maskBytes[py * W + px] = state.brushCls;
      }
    }
    state.polyVerts = [];
    redrawMaskLayer();
    redrawSceneUiLayer();
  }

  function setInstancePoint(slotIdx, kind, pt) {
    while (state.instances.length <= slotIdx) {
      var n = state.instances.length + 1;
      state.instances.push({ id: n, cx: pt.x, cy: pt.y, hx: pt.x, hy: Math.max(0, pt.y - 6), area: 0 });
    }
    var inst = state.instances[slotIdx];
    if (kind === "center") {
      inst.cx = pt.x;
      inst.cy = pt.y;
    } else {
      inst.hx = pt.x;
      inst.hy = pt.y;
    }
    redrawSceneUiLayer();
  }

  function saveCurrentSceneSample(goNext) {
    if (!state.currentSample || !state.maskBytes) return;
    apiJson("api/scene/samples/" + encodeURI(state.currentSample.sample_id), {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mask_base64: encodeBase64Bytes(state.maskBytes),
        instances: state.instances,
        verified: true
      })
    }).then(function () {
      toast("场景标注已保存并标记核验: " + state.currentSample.sample_id);
      loadOverview();
      loadSceneSamplesList();
      loadMissions();
      if (goNext) jumpNextUnverified();
    }).catch(function (e) { toast(e.message, true); });
  }

  function jumpNextUnverified() {
    for (var i = 0; i < state.sceneSamples.length; i++) {
      var s = state.sceneSamples[i];
      if (!s.verified && (!state.currentSample || s.sample_id !== state.currentSample.sample_id)) {
        openSceneSample(s.sample_id);
        return;
      }
    }
    toast("所有当前筛选样本均已核验!");
  }

  function initSceneEvents() {
    byId("btn-refresh-scene").addEventListener("click", loadSceneSamplesList);
    byId("scene-filter-ds").addEventListener("change", loadSceneSamplesList);
    byId("scene-filter-status").addEventListener("change", renderSceneSamplesList);
    byId("btn-scene-undo").addEventListener("click", function () {
      if (!state.undoStack.length) return;
      state.maskBytes = state.undoStack.pop();
      redrawMaskLayer();
    });
    byId("btn-scene-clear-inst").addEventListener("click", function () {
      state.instances = [];
      redrawSceneUiLayer();
    });
    byId("btn-scene-save").addEventListener("click", function () { saveCurrentSceneSample(false); });
    byId("btn-scene-next").addEventListener("click", jumpNextUnverified);

    document.querySelectorAll(".cls-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        state.brushCls = parseInt(b.getAttribute("data-cls"), 10);
        document.querySelectorAll(".cls-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
      });
    });
    document.querySelectorAll(".tool-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        state.brushTool = b.getAttribute("data-tool");
        document.querySelectorAll(".tool-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
      });
    });
    byId("scene-brush-size").addEventListener("input", function (e) {
      state.brushRadius = parseInt(e.target.value, 10) || 4;
      byId("scene-brush-val").textContent = String(state.brushRadius);
    });
    byId("scene-alpha").addEventListener("input", function (e) {
      state.maskAlpha = (parseInt(e.target.value, 10) || 50) / 100.0;
      redrawMaskLayer();
    });

    var ui = byId("scene-ui-canvas");
    ui.addEventListener("mousedown", function (e) {
      if (!state.maskBytes) return;
      var pt = canvasToSensor(e, ui);
      if (state.brushTool === "brush") {
        pushUndo();
        state.isPainting = true;
        paintBrushAt(pt);
      } else if (state.brushTool === "rect") {
        state.rectStart = pt;
      } else if (state.brushTool === "poly") {
        state.polyVerts.push([pt.x, pt.y]);
        redrawSceneUiLayer();
      } else if (state.brushTool === "p1_c") {
        setInstancePoint(0, "center", pt);
      } else if (state.brushTool === "p1_h") {
        setInstancePoint(0, "head", pt);
      } else if (state.brushTool === "p2_c") {
        setInstancePoint(1, "center", pt);
      } else if (state.brushTool === "p2_h") {
        setInstancePoint(1, "head", pt);
      }
    });
    ui.addEventListener("mousemove", function (e) {
      var pt = canvasToSensor(e, ui);
      state.hoverPt = pt;
      if (state.isPainting && state.brushTool === "brush") paintBrushAt(pt);
      redrawSceneUiLayer();
    });
    ui.addEventListener("dblclick", function () {
      if (state.brushTool === "poly") closePolyMask();
    });
    window.addEventListener("mouseup", function (e) {
      if (state.isPainting) state.isPainting = false;
      if (state.rectStart && state.brushTool === "rect") {
        var pt = canvasToSensor(e, ui);
        fillRectMask(state.rectStart, pt);
        state.rectStart = null;
      }
    });

    window.addEventListener("keydown", function (e) {
      if (!byId("tab-scene").classList.contains("active")) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        saveCurrentSceneSample(false);
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (state.undoStack.length) {
          state.maskBytes = state.undoStack.pop();
          redrawMaskLayer();
        }
        return;
      }
      if (e.key === "Enter" && state.brushTool === "poly") {
        closePolyMask();
      } else if (e.key === "1") document.querySelector(".cls-btn[data-cls='0']").click();
      else if (e.key === "2") document.querySelector(".cls-btn[data-cls='1']").click();
      else if (e.key === "3") document.querySelector(".cls-btn[data-cls='2']").click();
      else if (e.key.toLowerCase() === "b") document.querySelector(".tool-btn[data-tool='brush']").click();
      else if (e.key.toLowerCase() === "p") document.querySelector(".tool-btn[data-tool='poly']").click();
      else if (e.key.toLowerCase() === "r") document.querySelector(".tool-btn[data-tool='rect']").click();
      else if (e.key === "4") document.querySelector(".tool-btn[data-tool='p1_c']").click();
      else if (e.key === "5") document.querySelector(".tool-btn[data-tool='p1_h']").click();
      else if (e.key === "6") document.querySelector(".tool-btn[data-tool='p2_c']").click();
      else if (e.key === "7") document.querySelector(".tool-btn[data-tool='p2_h']").click();
      else if (e.key.toLowerCase() === "n") jumpNextUnverified();
    });
  }

  // ---------------- TAB 3: ACTION TIMELINE ----------------
  function loadActionForDataset(dsName) {
    if (!dsName) return;
    state.actionDataset = dsName;
    apiJson("api/action/annotations/" + encodeURIComponent(dsName)).then(function (d) {
      state.actionData = d.annotation;
      renderActionLists();
      loadActionFrame(0);
    }).catch(function (e) { toast(e.message, true); });
  }

  function loadActionFrame(idx) {
    if (!state.actionDataset) return;
    apiJson("api/datasets/" + encodeURIComponent(state.actionDataset) + "/frame?idx=" + idx)
      .then(function (d) {
        var fr = d.frame;
        state.actionFrameIdx = fr.frame_idx;
        state.actionFrameTotal = fr.total_frames;
        var sl = byId("action-frame-slider");
        sl.max = Math.max(0, fr.total_frames - 1);
        sl.value = fr.frame_idx;
        byId("action-frame-info").textContent = "帧 " + fr.frame_idx + " / " + fr.total_frames;
        var img = new Image();
        img.onload = function () {
          var ctx = byId("action-canvas").getContext("2d");
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(img, 0, 0, 640, 480);
        };
        img.src = fr.image_base64;
        renderActionTimelineBar();
      }).catch(function () {});
  }

  function renderActionTimelineBar() {
    var bar = byId("action-timeline-bar");
    bar.innerHTML = "";
    var total = Math.max(1, state.actionFrameTotal);
    if (!state.actionData) return;

    var colors = {
      STANDING: "#38bdf8",
      SITTING: "#a855f7",
      LYING_IN_BED: "#22c55e",
      LYING_FLOOR: "#ef4444"
    };
    state.actionData.posture_segments.forEach(function (seg) {
      var div = document.createElement("div");
      var left = (seg.start_frame / total) * 100;
      var width = Math.max(1, ((seg.end_frame - seg.start_frame + 1) / total) * 100);
      div.style.position = "absolute";
      div.style.left = left + "%";
      div.style.width = width + "%";
      div.style.top = "6px";
      div.style.height = "16px";
      div.style.background = colors[seg.label] || "#64748b";
      div.style.opacity = "0.75";
      div.title = seg.label + " [" + seg.start_frame + "-" + seg.end_frame + "]";
      bar.appendChild(div);
    });

    state.actionData.event_markers.forEach(function (ev) {
      var mk = document.createElement("div");
      mk.style.position = "absolute";
      mk.style.left = (ev.frame / total) * 100 + "%";
      mk.style.top = "0px";
      mk.style.width = "3px";
      mk.style.height = "36px";
      mk.style.background = "#f59e0b";
      mk.title = ev.event + " @" + ev.frame;
      bar.appendChild(mk);
    });

    var playhead = document.createElement("div");
    playhead.style.position = "absolute";
    playhead.style.left = (state.actionFrameIdx / total) * 100 + "%";
    playhead.style.top = "0";
    playhead.style.width = "2px";
    playhead.style.height = "36px";
    playhead.style.background = "#fff";
    bar.appendChild(playhead);
  }

  function renderActionLists() {
    if (!state.actionData) return;
    var segBox = byId("action-segments-list");
    segBox.innerHTML = "";
    state.actionData.posture_segments.forEach(function (seg, idx) {
      var item = document.createElement("div");
      item.className = "list-item";
      item.innerHTML =
        "<span class='mono'>" + seg.label + " [T" + seg.track_id + "] " + seg.start_frame + "-" + seg.end_frame + "</span>" +
        "<button class='btn btn-sm btn-danger'>删</button>";
      item.querySelector("span").addEventListener("click", function () { loadActionFrame(seg.start_frame); });
      item.querySelector("button").addEventListener("click", function () {
        state.actionData.posture_segments.splice(idx, 1);
        renderActionLists();
      });
      segBox.appendChild(item);
    });

    var evBox = byId("action-events-list");
    evBox.innerHTML = "";
    state.actionData.event_markers.forEach(function (ev, idx) {
      var item = document.createElement("div");
      item.className = "list-item";
      item.innerHTML =
        "<span class='mono'>" + ev.event + " @" + ev.frame + " (±" + ev.window_radius + ")</span>" +
        "<button class='btn btn-sm btn-danger'>删</button>";
      item.querySelector("span").addEventListener("click", function () { loadActionFrame(ev.frame); });
      item.querySelector("button").addEventListener("click", function () {
        state.actionData.event_markers.splice(idx, 1);
        renderActionLists();
      });
      evBox.appendChild(item);
    });

    var chkBox = byId("sop-checklist-box");
    chkBox.innerHTML = "";
    var list = state.actionData.sop_checklist || [];
    var tags = state.actionData.corner_tags || {};
    list.forEach(function (c) {
      var lbl = document.createElement("label");
      lbl.className = "inline-check";
      var cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = Boolean(tags[c.id]);
      cb.addEventListener("change", function () {
        state.actionData.corner_tags[c.id] = cb.checked;
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(c.label));
      chkBox.appendChild(lbl);
    });
    renderActionTimelineBar();
  }

  function initActionEvents() {
    byId("action-ds-select").addEventListener("change", function (e) {
      loadActionForDataset(e.target.value);
    });
    byId("action-frame-slider").addEventListener("input", function (e) {
      loadActionFrame(parseInt(e.target.value, 10) || 0);
    });
    byId("btn-act-step-back").addEventListener("click", function () {
      loadActionFrame(Math.max(0, state.actionFrameIdx - 5));
    });
    byId("btn-act-step-fwd").addEventListener("click", function () {
      loadActionFrame(Math.min(state.actionFrameTotal - 1, state.actionFrameIdx + 5));
    });
    byId("btn-act-play").addEventListener("click", function () {
      if (state.actionPlayTimer) {
        clearInterval(state.actionPlayTimer);
        state.actionPlayTimer = null;
      } else {
        state.actionPlayTimer = setInterval(function () {
          var next = state.actionFrameIdx + 1;
          if (next >= state.actionFrameTotal) next = 0;
          loadActionFrame(next);
        }, 250);
      }
    });
    byId("btn-mark-seg-start").addEventListener("click", function () {
      byId("act-seg-start").value = String(state.actionFrameIdx);
    });
    byId("btn-mark-seg-end").addEventListener("click", function () {
      byId("act-seg-end").value = String(state.actionFrameIdx);
    });
    byId("btn-add-segment").addEventListener("click", function () {
      if (!state.actionData) return;
      var s = parseInt(byId("act-seg-start").value, 10) || 0;
      var e = parseInt(byId("act-seg-end").value, 10) || 0;
      if (e < s) { toast("结束帧必须 >= 起始帧", true); return; }
      state.actionData.posture_segments.push({
        start_frame: s,
        end_frame: e,
        label: byId("act-seg-label").value,
        track_id: parseInt(byId("act-seg-tid").value, 10) || 0
      });
      renderActionLists();
    });
    byId("btn-add-event").addEventListener("click", function () {
      if (!state.actionData) return;
      var f = parseInt(byId("act-ev-frame").value, 10);
      if (isNaN(f)) f = state.actionFrameIdx;
      byId("act-ev-frame").value = String(state.actionFrameIdx);
      state.actionData.event_markers.push({
        frame: state.actionFrameIdx,
        event: byId("act-ev-type").value,
        track_id: parseInt(byId("act-seg-tid").value, 10) || 0,
        window_radius: parseInt(byId("act-ev-rad").value, 10) || 8
      });
      renderActionLists();
    });
    byId("btn-scan-tracks").addEventListener("click", function () {
      if (!state.actionDataset) return;
      byId("action-tracks-box").textContent = "正在运行检测与多目标追踪扫描...";
      apiJson("api/action/tracks/" + encodeURIComponent(state.actionDataset) + "?max_frames=600")
        .then(function (d) {
          var trs = d.summary.tracks || [];
          byId("action-tracks-box").textContent = trs.length
            ? trs.map(function (t) { return "Track #" + t.track_id + ": 帧 " + t.first_frame + "~" + t.last_frame + " (" + t.count + "帧)"; }).join("\n")
            : "前 600 帧未检测到稳定追踪目标";
        }).catch(function (e) { toast(e.message, true); });
    });
    byId("btn-save-action").addEventListener("click", function () {
      if (!state.actionDataset || !state.actionData) return;
      apiJson("api/action/annotations/" + encodeURIComponent(state.actionDataset), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.actionData)
      }).then(function () {
        toast("动作时序标注已保存");
        loadOverview();
        loadMissions();
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  // ---------------- TAB 4: TRAINING JOBS ----------------
  function startJob(jobType, params) {
    apiJson("api/jobs/" + encodeURIComponent(jobType), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params || {})
    }).then(function (d) {
      toast("已启动后台任务: " + d.job.job_type);
      loadJobs();
      watchJob(d.job.job_id);
      loadOverview();
      loadMissions();
    }).catch(function (e) { toast(e.message, true); });
  }

  function loadJobs() {
    apiJson("api/jobs").then(function (d) {
      var box = byId("jobs-list");
      box.innerHTML = "";
      (d.jobs || []).forEach(function (j) {
        var el = document.createElement("div");
        el.className = "list-item" + (state.activeJobId === j.job_id ? " active" : "");
        el.innerHTML =
          "<div><div class='mono'>" + j.job_type + "</div>" +
          "<div class='muted mono'>" + j.job_id + "</div></div>" +
          "<span class='badge " + (j.status === "succeeded" ? "badge-ok" : "badge-warn") + "'>" + j.status + "</span>";
        el.addEventListener("click", function () { watchJob(j.job_id); });
        box.appendChild(el);
      });
    }).catch(function () {});
  }

  function watchJob(jobId) {
    state.activeJobId = jobId;
    state.lastLogLine = 0;
    byId("job-log-view").textContent = "";
    byId("job-log-title").textContent = "运行日志: " + jobId;
    if (state.jobPollTimer) clearInterval(state.jobPollTimer);

    function poll() {
      apiJson("api/jobs/" + encodeURIComponent(jobId) + "?since_line=" + state.lastLogLine)
        .then(function (d) {
          var j = d.job;
          if (j.log_lines && j.log_lines.length) {
            var pre = byId("job-log-view");
            pre.textContent += j.log_lines.join("\n") + "\n";
            pre.scrollTop = pre.scrollHeight;
            state.lastLogLine = j.total_lines;
          }
          if (j.status !== "queued" && j.status !== "running") {
            clearInterval(state.jobPollTimer);
            state.jobPollTimer = null;
            loadJobs();
            loadOverview();
            loadMissions();
            if (j.job_type === "benchmark_ab" && j.status === "succeeded") {
              toast("A/B 评测完成: " + (j.exp_id || ""));
              loadExperiments();
            }
          }
        }).catch(function () {});
    }
    poll();
    state.jobPollTimer = setInterval(poll, 1200);
  }

  function initTrainEvents() {
    byId("btn-job-extract").addEventListener("click", function () {
      startJob("extract_prelabels", { max_frames: parseInt(byId("job-extract-max").value, 10) || 80 });
    });
    byId("btn-job-scene").addEventListener("click", function () {
      startJob("train_scene", {
        epochs: parseInt(byId("job-scene-ep").value, 10) || 25,
        batch_size: parseInt(byId("job-scene-bs").value, 10) || 16,
        use_manual_annotations: byId("job-scene-use-manual").checked
      });
    });
    byId("btn-job-action").addEventListener("click", function () {
      startJob("train_action", {
        epochs: parseInt(byId("job-action-ep").value, 10) || 35,
        batch_size: parseInt(byId("job-action-bs").value, 10) || 64,
        use_real_annotations: byId("job-action-use-real").checked
      });
    });
    byId("btn-job-bench").addEventListener("click", function () {
      startJob("benchmark_ab", {
        exp_id: byId("job-bench-exp").value.trim(),
        models_source: byId("job-bench-src").value
      });
    });
    byId("btn-refresh-jobs").addEventListener("click", loadJobs);
    byId("btn-cancel-job").addEventListener("click", function () {
      if (!state.activeJobId) return;
      apiJson("api/jobs/" + encodeURIComponent(state.activeJobId) + "/cancel", { method: "POST" })
        .then(function () { toast("已发送终止指令"); loadJobs(); })
        .catch(function (e) { toast(e.message, true); });
    });
  }

  // ---------------- TAB 5: EVALUATION & PUBLISH ----------------
  function loadExperiments() {
    apiJson("api/experiments").then(function (d) {
      state.experiments = d.experiments || [];
      var sel = byId("eval-exp-select");
      var cur = sel.value;
      sel.innerHTML = "";
      state.experiments.forEach(function (ex) {
        var opt = document.createElement("option");
        opt.value = ex.exp_id;
        opt.textContent = ex.exp_id + (ex.auto_gates_passed ? " [AutoPASS]" : "");
        sel.appendChild(opt);
      });
      if (cur && state.experiments.some(function (e) { return e.exp_id === cur; })) {
        sel.value = cur;
      }
      if (sel.value) openExperiment(sel.value);
    }).catch(function (e) { toast(e.message, true); });
  }

  function openExperiment(expId) {
    apiJson("api/experiments/" + encodeURIComponent(expId)).then(function (d) {
      var rep = d.report;
      state.currentReport = rep;
      renderReport(rep);
    }).catch(function (e) { toast(e.message, true); });
  }

  function renderReport(rep) {
    var gates = rep.gates || [];
    var grid = byId("gates-grid");
    grid.innerHTML = "";
    var humanPassed = false;
    gates.forEach(function (g) {
      var cls = g.passed ? "pass" : (g.status === "pending_human" ? "pending" : "fail");
      if (g.id === "gate_6_human_signoff" && g.passed) humanPassed = true;
      var card = document.createElement("div");
      card.className = "gate-card " + cls;
      card.innerHTML =
        "<div><strong>" + g.title + "</strong></div>" +
        "<div class='mono' style='margin:4px 0'>" + g.status + "</div>" +
        "<div class='muted'>" + (g.summary || "") + "</div>";
      grid.appendChild(card);
    });

    var cb = byId("eval-human-confirm");
    cb.checked = humanPassed;
    updatePublishBtn();

    var tbody = byId("eval-metrics-table").querySelector("tbody");
    tbody.innerHTML = "";
    (rep.dataset_runs || []).forEach(function (r) {
      var tr = document.createElement("tr");
      tr.innerHTML =
        "<td class='mono'>" + r.dataset + "</td>" +
        "<td class='mono'>" + r.mount_mode + " / " + r.device_profile + "</td>" +
        "<td class='mono'>" + r.active_backend + "</td>" +
        "<td class='mono'>" + r.frame_count + "</td>" +
        "<td class='mono'>" + r.median_ms + "</td>" +
        "<td class='mono'>" + r.p95_ms + "</td>" +
        "<td class='mono'>" + r.confirmed_falls_total + "</td>" +
        "<td class='mono'>" + r.bed_occupancy_pct + "%</td>" +
        "<td class='mono'>" + r.avg_bed_pixels + "</td>" +
        "<td>" + (r.is_holdout ? "<span class='badge badge-holdout'>HOLDOUT</span>" : "TRAIN") + "</td>";
      tbody.appendChild(tr);
    });

    var gal = byId("eval-gallery");
    gal.innerHTML = "";
    (rep.contact_sheets || []).forEach(function (name) {
      var card = document.createElement("div");
      card.className = "sheet-card";
      card.innerHTML =
        "<div class='mono muted'>" + name + "</div>" +
        "<img src='api/experiments/" + encodeURIComponent(rep.exp_id) + "/files/" + encodeURIComponent(name) + "' alt='" + name + "' />";
      gal.appendChild(card);
    });
  }

  function updatePublishBtn() {
    var autoOk = Boolean(state.currentReport && state.currentReport.auto_gates_passed);
    var humanOk = Boolean(byId("eval-human-confirm").checked);
    byId("btn-publish-models").disabled = !(autoOk && humanOk);
  }

  function initEvalEvents() {
    byId("btn-refresh-eval").addEventListener("click", loadExperiments);
    byId("eval-exp-select").addEventListener("change", function (e) { openExperiment(e.target.value); });
    byId("eval-human-confirm").addEventListener("change", updatePublishBtn);

    byId("btn-signoff-only").addEventListener("click", function () {
      if (!state.currentReport) return;
      apiJson("api/experiments/" + encodeURIComponent(state.currentReport.exp_id) + "/signoff", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approved: byId("eval-human-confirm").checked })
      }).then(function (d) {
        state.currentReport = d.report;
        renderReport(d.report);
        loadMissions();
        toast("人工复核状态已记录");
      }).catch(function (e) { toast(e.message, true); });
    });

    byId("btn-publish-models").addEventListener("click", function () {
      if (!state.currentReport) return;
      apiJson("api/publish", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          exp_id: state.currentReport.exp_id,
          confirm_human_signoff: byId("eval-human-confirm").checked,
          sync_sanjia: true
        })
      }).then(function (d) {
        loadMissions();
        toast("发布成功: " + (d.published.ts_models_dir || "code/ts + code/sanjia"));
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTabs();
    initMissionEvents();
    initDatasetEvents();
    initSceneEvents();
    initActionEvents();
    initTrainEvents();
    initEvalEvents();
    loadOverview();
    loadDatasets().then(loadMissions);
  });
})();
