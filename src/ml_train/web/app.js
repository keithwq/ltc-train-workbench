(function () {
  "use strict";

  var W = 160;
  var H = 120;
  var SCALE = 4;

  var POSTURE_CN = {
    STANDING: "站立/走动",
    SITTING: "坐着/床边",
    LYING_IN_BED: "躺在床上",
    LYING_FLOOR: "倒在地上"
  };

  var EVENT_CN = {
    fall_impact: "猛然摔倒",
    fall_down: "滑坐/缓慢倒地",
    bed_care: "床边照护(非跌倒)"
  };

  var JOB_TYPE_CN = {
    extract_prelabels: "批量挑关键画面",
    train_scene: "训练识人识床",
    train_action: "训练动作与跌倒",
    benchmark_ab: "全面考试评测"
  };

  var JOB_STATUS_CN = {
    queued: "排队中",
    running: "运行中",
    succeeded: "已完成",
    failed: "失败",
    cancelled: "已停止"
  };

  var MOUNT_CN = {
    top_down: "顶装俯视",
    side_angled: "侧装斜视"
  };

  var GATE_STATUS_CN = {
    passed: "已通过",
    pending_human: "待你确认",
    failed: "未通过"
  };

  var ONBOARD_STORAGE_KEY = "mi1602_coach_setup_v2";

  var MOUNT_GUIDES = {
    head_wall: {
      label: "床头墙（标准 · 水平折角45°）",
      img: "static/assets/place_head_wall.svg",
      caption: "标准摆法：设备装在床头同面墙，向右平移 75cm，镜头向床头水平折角约 45°。",
      specs: [
        { k: "装机墙面", v: "床头同面墙" },
        { k: "向右平移", v: "+75 cm" },
        { k: "水平折角", v: "≈ 45°" },
        { k: "装机高度", v: "110 cm" }
      ],
      rules: [
        { badge: "放床", html: "床头紧贴床头墙，枕头靠墙一侧，<strong>床旁留 ≥ 60cm</strong> 安全通道" },
        { badge: "装机", html: "装在床头同一平面墙上，距床垫高 <strong>110cm</strong>、从心脏中轴<strong>向右平移 75cm</strong>" },
        { badge: "折角", html: "机身保持竖直，镜头向床头<strong>水平折角 ≈ 45°</strong>（与墙面夹角 45°），同步罩住整床与旁侧垫区" }
      ]
    },
    side_wall: {
      label: "床侧墙（备选）",
      img: "static/assets/place_side_wall.svg",
      caption: "床侧墙备选：床沿侧墙平行摆放，设备高 110cm 下俯 52° 对准胸口。",
      specs: [
        { k: "装机高度", v: "110 cm" },
        { k: "偏离心脏", v: "75 cm" },
        { k: "下俯角度", v: "50°~55°" },
        { k: "斜距上限", v: "≤ 1.5 m" }
      ],
      rules: [
        { badge: "放床", html: "床沿侧墙平行摆放（枕头朝固定一侧），床边留出 <strong>≥ 50cm</strong> 通道" },
        { badge: "装机", html: "装在床侧墙，距床垫高 <strong>110cm</strong>、横向偏心脏 <strong>75cm</strong>" },
        { badge: "对准", html: "镜头下俯 <strong>50°~55°</strong>（斜距 1.19m），88° 广角罩住整张床与床边地面" }
      ]
    },
    top_down: {
      label: "顶装 / 支架俯视",
      img: "static/assets/place_top_down.svg",
      caption: "顶装/支架俯视：床摆在镜头正下方居中，四周留出 ≥50cm 地面跌倒可见区。",
      specs: [
        { k: "镜头朝向", v: "正上方垂直" },
        { k: "四周留边", v: "≥ 50 cm" },
        { k: "推荐高度", v: "≤ 1.5 m" }
      ],
      rules: [
        { badge: "放床", html: "把床摆在支架或吸顶位置正下方居中，避开高衣柜遮挡" },
        { badge: "装机", html: "天花板或落地支架垂直朝下，确保 88°×66° 视野罩住全床" },
        { badge: "留边", html: "床四周尽量带出 <strong>≥ 50cm</strong> 地面范围，方便识别床边跌倒" }
      ]
    }
  };

  var DEVIATION_DIAGRAMS = {
    angled_bed: {
      img: "static/assets/place_angled_bed.svg",
      caption: "墙角斜装不用拆改：第 3 步框床点选「多边形」贴紧斜床 4 角即可。",
      specs: [
        { k: "不用拆装", v: "保留原位" },
        { k: "框床工具", v: "点选多边形 4 角" }
      ]
    },
    heat_or_block: {
      img: "static/assets/place_heat_clear.svg",
      caption: "开录前关掉/挪走台灯与电热毯，拉开窗帘，避开玻璃亚克力遮挡。",
      specs: [
        { k: "清走热源", v: "台灯 / 电热毯" },
        { k: "防遮挡", v: "拉开窗帘" }
      ]
    }
  };

  var DEVIATION_ADVICE = {
    too_far: {
      label: "装高了 / 离床超过 1.5 米",
      impact: "雷达有效距离上限 1.5m，装太远呼吸心率偏弱。",
      fix: "俯角调陡尽量拉近；无法改动时重点录第 2、4 场补偿。",
      focusScripts: ["s2_lie", "s4_fall"]
    },
    no_yaw: {
      label: "床头墙没法内旋 45°",
      impact: "正对床尾直拍，睡偏一侧时雷达可能偏出波束。",
      fix: "底座略向床中轴偏转，重点录第 2、5 场。",
      focusScripts: ["s2_lie", "s5_care"]
    },
    heat_or_block: {
      label: "画面有暖气/台灯/窗帘遮挡",
      impact: "强热源与遮挡会让模型误判人体或余温。",
      fix: "先关/移热源并拉开窗帘；第 1 场务必拍足 15 秒空床冷却。",
      focusScripts: ["s1_cooldown"]
    },
    angled_bed: {
      label: "装在墙角，床斜着入画",
      impact: "普通方框会把地面框进床区，造成跌倒误判。",
      fix: "不用拆装！框床用多边形点 4 角，重点录第 3、4 场。",
      focusScripts: ["s3_sit", "s4_fall"]
    }
  };

  var RECORD_SCRIPTS = [
    {
      id: "s1_cooldown",
      shortLabel: "1 空床余温",
      img: "static/assets/act_1_cooldown.png",
      title: "第 1 场：空床与余温冷却",
      duration: "约 45 秒",
      focusNote: "你刚标记过画面有热源/遮挡：人离开后务必多拍足 15 秒空床冷却！",
      cues: [
        { head: "先拍 15 秒空床", detail: "点下方录制后人先不在画面，留一段干净底图" },
        { head: "上床平躺 15 秒", detail: "正常躺上床面，让床垫留出自然体温印子" },
        { head: "走出房间等 15 秒", detail: "离开镜头范围，录下余温慢慢变淡冷却" }
      ]
    },
    {
      id: "s2_lie",
      shortLabel: "2 盖被卧床",
      img: "static/assets/act_2_blanket_lie.png",
      title: "第 2 场：正常卧床与盖被翻身",
      duration: "约 40 秒",
      focusNote: "装得较高或偏心时，多拍日常盖被翻身 2 次，帮模型稳稳认出人体。",
      cues: [
        { head: "躺下盖上日常被子", detail: "露出头部自然仰卧 15 秒，贴近真实夜间睡姿" },
        { head: "左右翻身各停 10 秒", detail: "朝左、朝右侧卧翻身 2 次，适应姿态变化" },
        { head: "自然放松即可", detail: "让模型记住露头 + 被子遮挡也算人在床上" }
      ]
    },
    {
      id: "s3_sit",
      shortLabel: "3 床边久坐",
      img: "static/assets/act_3_bedside_sit.png",
      title: "第 3 场：床边坐起与久坐",
      duration: "约 30 秒",
      focusNote: "斜床位重点：这一场教模型分清「床边稳坐」和「地上跌倒」。",
      cues: [
        { head: "从躺姿坐起身", detail: "正常从床上坐起来，双脚垂到床边地面" },
        { head: "稳坐床沿 15 秒", detail: "保持坐姿微微晃动上身，别马上躺回去" },
        { head: "站直 5 秒结束", detail: "起身站稳后停止录制，覆盖日常离床动作" }
      ]
    },
    {
      id: "s4_fall",
      shortLabel: "4 模拟摔倒",
      img: "static/assets/act_4_padded_fall.png",
      title: "第 4 场：安全模拟摔倒（先铺软垫）",
      duration: "约 40 秒",
      focusNote: "防漏报关键场次：务必先在床边铺好厚软垫，放轻动作演示快倒 + 慢滑！",
      cues: [
        { head: "床边先铺厚软垫", detail: "切换「实时热像画面」确认软垫落在视野内" },
        { head: "顺势躺倒垫上 10 秒", detail: "安全演示快速倒地不起，在软垫上静止 10 秒" },
        { head: "扶床缓慢滑坐 10 秒", detail: "起身再扶床慢滑到软垫上，教会模型抓慢跌倒" }
      ]
    },
    {
      id: "s5_care",
      shortLabel: "5 双人照护",
      img: "static/assets/act_5_dual_care.png",
      title: "第 5 场：双人床边照护（可选）",
      duration: "约 40 秒",
      focusNote: "有陪护配合时建议拍一段，防止护工床边弯腰盖被误触发跌倒报警。",
      cues: [
        { head: "1 人盖被躺在床上", detail: "正常平躺或侧卧在床框范围内" },
        { head: "另 1 人床边弯腰照护", detail: "弯腰拉被角、递水或轻扶起身" },
        { head: "护工直身离开", detail: "帮助模型分清「护理弯腰」不是真跌倒" }
      ]
    }
  ];

  var STEP_VISUALS = {
    select_and_roi: "static/assets/mount_top_down.svg",
    baseline_dataset_check: "static/assets/mount_top_down.svg",
    extract_keyframes: "static/assets/guide_scene_example.svg",
    annotate_scene: "static/assets/guide_scene_example.svg",
    annotate_action: "static/assets/card_action_tune.svg",
    train_models: "static/assets/card_full_finetune.svg",
    train_scene_only: "static/assets/card_scene_fix.svg",
    train_action_only: "static/assets/card_action_tune.svg",
    eval_and_publish: "static/assets/card_baseline_audit.svg",
    eval_baseline: "static/assets/card_baseline_audit.svg"
  };

  var TEMPLATE_META = {
    fixed_full_finetune: {
      img: "static/assets/card_full_finetune.svg",
      short: "从框定床位到 6 门禁上线的全流程手把手带练，适合首次优化或新房间。",
      terms: ["bed_roi", "onnx"]
    },
    scene_separation_fix: {
      img: "static/assets/card_scene_fix.svg",
      short: "专治盖被漏检、床垫余温误报与双人粘连，只改画面并轻量微调。",
      terms: ["scene_net", "features_6ch"]
    },
    fall_action_tuning: {
      img: "static/assets/card_action_tune.svg",
      short: "强化慢速跌倒检出，区分真实摔倒与护工床边弯腰照护。",
      terms: ["action_net"]
    },
    baseline_audit_only: {
      img: "static/assets/card_baseline_audit.svg",
      short: "完全不动线上模型，只在锁定考试集上做一次安全体检与看图摸底。",
      terms: ["gates_ab", "holdout_eval"]
    }
  };

  var TERM_GLOSSARY = {
    bed_roi: {
      term: "BedROI",
      cn: "床位先验框",
      img: "static/assets/mount_top_down.svg",
      what: "你在热成像画面里框出来的“床的固定范围”。",
      why: "人起身离开后，床垫上会留下一块余温。先告诉模型床在哪里，就能防住把床垫余温误判成“有人倒地”。",
      tip: "安心建议：框住整张床即可，稍微留宽一点点没关系；如果是便携无固定床位款，取消勾选即可。"
    },
    holdout_eval: {
      term: "holdout_eval",
      cn: "自动隔离的考试集",
      img: "static/assets/card_baseline_audit.svg",
      what: "专门留出来当“期末考试卷”的录像目录，工作台从底层禁止把它用于标注或训练。",
      why: "如果用训练过的录像去测准确率，就像让学生提前背过原题，遇到新房间一样会出错。",
      tip: "安心建议：系统已自动上锁保护，页面上能挑到的全部都是训练录像，不会泄题。"
    },
    features_6ch: {
      term: "6ch (features.npz)",
      cn: "6 通道时序热像特征",
      img: "static/assets/guide_scene_example.svg",
      what: "挑帧时系统顺带提取的 6 层温度变化上下文（当前温度、相对背景温差、刚离开时的冷却趋势等）。",
      why: "单看一张静态灰白图很难分清“刚躺下的人”和“人刚走留下的热印子”，6 层上下文能让模型一眼辨别。",
      tip: "安心建议：点「自动挑关键画面」时会自动打包好，你完全不需要手动管理 .npz 文件。"
    },
    scene_net: {
      term: "ThermalSceneNet",
      cn: "识人识床视觉模型",
      img: "static/assets/card_scene_fix.svg",
      what: "负责看懂每帧画面里哪里是“床”、哪里是“人”，并找准双人中心和头部位置的轻量模型。",
      why: "先把人和床、余温分干净，后续判断卧床、起夜和双人照护才会稳定不误报。",
      tip: "安心建议：只有在「2. 涂抹人床」新改了画面或新加了房间录像时才需要重训它。"
    },
    action_net: {
      term: "ThermalActionNet",
      cn: "时序动作与跌倒模型",
      img: "static/assets/card_action_tune.svg",
      what: "连续观察 16 帧人体位置和姿态变化，判断是站立、坐着、卧床还是真跌倒的时序模型。",
      why: "单张图分不清“蹲下捡东西”和“摔倒瞬间”，必须连着看十几帧的动作轨迹才能判准。",
      tip: "安心建议：训练前在「3. 标记动作」标出几段代表性跌倒与照护片段即可，参数保持默认。"
    },
    epochs_batch: {
      term: "Epochs / Batch",
      cn: "训练轮数与批大小",
      img: "",
      what: "Epochs 是模型把全部教学样本反复学多少遍；Batch 是每次同时看几张图做对比修正。",
      why: "学太少记不住新纠错，学太多容易死记硬背导致新房间泛化变差。",
      tip: "安心建议：默认数值（25 / 35 轮）已针对本机规模调好，直接点训练即可。"
    },
    onnx: {
      term: "ONNX",
      cn: "轻量化模型权重格式",
      img: "static/assets/card_full_finetune.svg",
      what: "训练完成后导出的单文件轻量模型（.onnx），可以直接放到现场监控设备里高速推理。",
      why: "体积极小、运行快，不需要带着沉重的训练框架就能独立部署。",
      tip: "安心建议：训练后先存放在本地测试区，只有通过全部 6 项体检才会覆盖到现场目录。"
    },
    gates_ab: {
      term: "6 门禁 A/B 评测",
      cn: "6 项上线安全体检",
      img: "static/assets/card_baseline_audit.svg",
      what: "拿新模型（B）和旧基线（A）在锁定考试集上公平比拼：5 项自动硬门禁 + 第 6 项你肉眼抽检确认。",
      why: "防止修好了某个场景却把原本正常的跌倒检出或推理速度搞退步，守住最后一道安全门。",
      tip: "安心建议：5 项自动体检全绿、肉眼看对比图也分得干净，再勾选确认发布即可。"
    },
    track_id: {
      term: "Track ID",
      cn: "多目标人物编号",
      img: "",
      what: "当画面里同时有 2 个人（例如老人与护工）时，系统给每个人分配的追踪编号（#1 / #2）。",
      why: "用来区分谁躺在床上、谁站在床边照护，防止两人动作混淆。",
      tip: "安心建议：单人录像不需要管这个编号，保持默认 1 或 0 即可。"
    }
  };

  var state = {
    researchRoot: "",
    overview: null,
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
    showHistorySidebar: false,
    currentTab: "mission",

    dirty: {
      ds: false,
      scene: false,
      action: false
    },

    activeDevPreview: null,
    localSources: [],
    liveViewMode: "guide",
    liveStatus: null,
    livePollTimer: null,
    lastRecordedByScene: {},

    onboarding: {
      stage: "placement",
      mountChoice: "head_wall",
      hasDeviation: false,
      deviations: [],
      confirmed: false,
      slideIndex: 0,
      scriptsDone: {}
    }
  };

  function loadOnboardingState() {
    try {
      var raw = window.localStorage ? window.localStorage.getItem(ONBOARD_STORAGE_KEY) : null;
      if (!raw) return;
      var parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        state.onboarding.stage = parsed.stage || "placement";
        state.onboarding.mountChoice = parsed.mountChoice || "head_wall";
        state.onboarding.hasDeviation = Boolean(parsed.hasDeviation);
        state.onboarding.deviations = Array.isArray(parsed.deviations) ? parsed.deviations : [];
        state.onboarding.confirmed = Boolean(parsed.confirmed);
        state.onboarding.slideIndex = clamp(parseInt(parsed.slideIndex, 10) || 0, 0, RECORD_SCRIPTS.length - 1);
        state.onboarding.scriptsDone = parsed.scriptsDone && typeof parsed.scriptsDone === "object" ? parsed.scriptsDone : {};
      }
    } catch (_e) {}
  }

  function saveOnboardingState() {
    try {
      if (window.localStorage) {
        window.localStorage.setItem(ONBOARD_STORAGE_KEY, JSON.stringify(state.onboarding));
      }
    } catch (_e) {}
  }

  function byId(id) {
    return document.getElementById(id);
  }

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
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

  function copyTextToClipboard(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(function () {
        fallbackCopyText(text);
      });
    }
    fallbackCopyText(text);
    return Promise.resolve();
  }

  function fallbackCopyText(text) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_e) {}
    document.body.removeChild(ta);
  }

  function getTrainBatchesPathHint() {
    if (state.researchRoot) {
      var sep = state.researchRoot.indexOf("\\") >= 0 ? "\\" : "/";
      return state.researchRoot.replace(/[\\/]+$/, "") + sep + "datasets" + sep + "train_batches";
    }
    return "datasets/train_batches/";
  }

  // ---------------- TERM POPOVER ----------------
  function closeTermPopover() {
    var pop = byId("term-popover");
    if (pop) pop.classList.add("hidden");
  }

  function openTermPopover(termKey, anchorEl) {
    var info = TERM_GLOSSARY[termKey];
    var pop = byId("term-popover");
    if (!info || !pop) return;

    byId("tp-term").textContent = info.term;
    byId("tp-title").textContent = info.cn;
    byId("tp-what").textContent = info.what;
    byId("tp-why").textContent = info.why;
    byId("tp-tip").textContent = info.tip;

    var img = byId("tp-img");
    if (info.img) {
      img.src = info.img;
      img.alt = info.cn;
      img.classList.remove("hidden");
    } else {
      img.classList.add("hidden");
    }

    pop.classList.remove("hidden");

    // Position safely inside viewport
    var rect = anchorEl.getBoundingClientRect();
    var popW = pop.offsetWidth || 340;
    var popH = pop.offsetHeight || 280;
    var left = clamp(rect.left, 12, window.innerWidth - popW - 12);
    var top = rect.bottom + 8;
    if (top + popH > window.innerHeight - 12) {
      top = Math.max(12, rect.top - popH - 8);
    }
    pop.style.left = Math.round(left) + "px";
    pop.style.top = Math.round(top) + "px";
  }

  function initTermPopover() {
    document.addEventListener("click", function (e) {
      var chip = e.target.closest ? e.target.closest(".term-chip") : null;
      if (chip) {
        e.preventDefault();
        e.stopPropagation();
        openTermPopover(chip.getAttribute("data-term"), chip);
        return;
      }
      var pop = byId("term-popover");
      if (pop && !pop.classList.contains("hidden") && !pop.contains(e.target)) {
        closeTermPopover();
      }
    });
    var closeBtn = byId("btn-tp-close");
    if (closeBtn) closeBtn.addEventListener("click", closeTermPopover);
    window.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeTermPopover();
    });
  }

  // ---------------- DIRTY / SAVED STATUS PILL ----------------
  function setDirtyState(scope, isDirty, hasSaved) {
    state.dirty[scope] = Boolean(isDirty);
    var idMap = {
      ds: "ds-dirty-pill",
      scene: "scene-dirty-pill",
      action: "action-dirty-pill"
    };
    var pill = byId(idMap[scope]);
    if (!pill) return;

    pill.classList.remove("is-saved", "is-dirty");
    if (scope === "ds") {
      var dsObj = state.selectedDataset ? getDatasetObj(state.selectedDataset) : null;
      var isHold = Boolean(dsObj && dsObj.is_holdout);
      var saveBtn = byId("btn-save-config");
      var extBtn = byId("btn-extract-keyframes");
      if (!state.selectedDataset) {
        pill.textContent = "待选录像";
      } else if (isDirty) {
        pill.textContent = "● 有未保存改动";
        pill.classList.add("is-dirty");
      } else if (hasSaved) {
        pill.textContent = "✓ 已录入床位";
        pill.classList.add("is-saved");
      } else {
        pill.textContent = "尚未保存床位";
      }
      if (saveBtn && extBtn) {
        var readyNext = !isHold && !isDirty && Boolean(hasSaved);
        saveBtn.classList.toggle("btn-primary", !readyNext);
        extBtn.classList.toggle("btn-primary", readyNext);
      }
    } else if (scope === "scene") {
      if (!state.currentSample) {
        pill.textContent = "待选画面";
      } else if (isDirty) {
        pill.textContent = "● 有未保存涂抹";
        pill.classList.add("is-dirty");
      } else if (hasSaved) {
        pill.textContent = "✓ 已核验录入";
        pill.classList.add("is-saved");
      } else {
        pill.textContent = "待涂抹确认";
      }
    } else if (scope === "action") {
      if (!state.actionDataset) {
        pill.textContent = "待选录像";
      } else if (isDirty) {
        pill.textContent = "● 有未保存标注";
        pill.classList.add("is-dirty");
      } else if (hasSaved) {
        pill.textContent = "✓ 已录入动作";
        pill.classList.add("is-saved");
      } else {
        pill.textContent = "尚未标动作";
      }
    }
  }

  // ---------------- PER-STEP HANDOFF RECEIPTS & TAB DOTS ----------------
  function makeReceiptPill(text, ok, targetTab, title) {
    var cls = "receipt-pill " + (ok ? "ok" : "pending");
    var icon = ok ? "✓" : "○";
    return "<button type='button' class='" + cls + "' data-jump-tab='" + esc(targetTab || "") + "' title='" + esc(title || "") + "'>" +
      "<span>" + icon + "</span><span>" + esc(text) + "</span></button>";
  }

  function bindReceiptClicks(container) {
    if (!container) return;
    container.querySelectorAll("[data-jump-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var t = btn.getAttribute("data-jump-tab");
        if (t) activateTab(t);
      });
    });
  }

  function updateTabDots(ov) {
    var ds = ov && ov.datasets ? ov.datasets : {};
    var an = ov && ov.annotations ? ov.annotations : {};
    var cm = ov && ov.candidate_models ? ov.candidate_models : {};
    var exps = (ov && ov.experiments) || state.experiments || [];

    var trainCnt = ds.train_count || 0;
    var cfgCnt = ds.configured_train_count || 0;
    var scVer = an.scene_verified || 0;
    var actCnt = (an.action_datasets || []).length;
    var modelsReady = Boolean(cm.has_scene || cm.has_action);
    var expReady = exps.length > 0;

    function setDot(id, done, partial) {
      var el = byId(id);
      if (!el) return;
      el.classList.toggle("is-done", Boolean(done));
      el.classList.toggle("is-partial", Boolean(!done && partial));
    }

    setDot("tab-dot-datasets", trainCnt > 0 && cfgCnt >= trainCnt, cfgCnt > 0);
    setDot("tab-dot-scene", scVer > 0, (an.scene_total || 0) > 0);
    setDot("tab-dot-action", actCnt > 0, false);
    setDot("tab-dot-train", Boolean(cm.has_scene && cm.has_action), modelsReady);
    setDot("tab-dot-eval", expReady, false);
  }

  function updateTrainPrimaryFocus(cm) {
    var bSc = byId("btn-job-scene");
    var bAct = byId("btn-job-action");
    var bBen = byId("btn-job-bench");
    if (!bSc || !bAct || !bBen) return;

    var hasSc = Boolean(cm && cm.has_scene);
    var hasAct = Boolean(cm && cm.has_action);
    var focusIdx = !hasSc ? 1 : (!hasAct ? 2 : 3);

    bSc.classList.toggle("btn-primary", focusIdx === 1);
    bSc.textContent = hasSc ? "✓ 识人识床已训练（可重训）" : "开始训练（识人识床）";

    bAct.classList.toggle("btn-primary", focusIdx === 2);
    bAct.textContent = hasAct ? "✓ 动作跌倒已训练（可重训）" : "开始训练（动作跌倒）";

    bBen.classList.toggle("btn-primary", focusIdx === 3);
    bBen.textContent = "开始全面考试评测";
  }

  function renderAllReceipts() {
    var ov = state.overview || {};
    var ds = ov.datasets || {};
    var an = ov.annotations || {};
    var cm = ov.candidate_models || {};
    var exps = ov.experiments || state.experiments || [];

    updateTabDots(ov);
    updateTrainPrimaryFocus(cm);

    var trainCnt = ds.train_count || 0;
    var cfgCnt = ds.configured_train_count || 0;
    var holdCnt = ds.holdout_count || 0;
    var scTot = an.scene_total || 0;
    var scVer = an.scene_verified || 0;
    var scNpz = an.scene_with_npz || 0;
    var actDs = (an.action_datasets || []).length;
    var actSeg = an.action_segments_total || 0;
    var actEv = an.action_events_total || 0;

    // 1. Tab 1 Receipt (in Stage 1C ROI work view)
    var rDs = byId("receipt-datasets");
    if (rDs) {
      var showDsRec = state.datasets.length > 0;
      rDs.classList.toggle("hidden", !showDsRec);
      if (showDsRec) {
        var placeLabel = state.onboarding.hasDeviation && state.onboarding.deviations.length
          ? ("已记 " + state.onboarding.deviations.length + " 项摆机偏差")
          : (state.onboarding.confirmed ? "摆机已按标准确认" : "摆机信息已就绪");
        rDs.innerHTML =
          "<div class='handoff-left'><span class='handoff-label'>前置准备</span>" +
          makeReceiptPill(placeLabel, true, "", "点击左侧上方轨道可回看摆机或剧本") +
          makeReceiptPill("已设床位 " + cfgCnt + "/" + trainCnt + " 批", cfgCnt > 0, "", "") +
          "</div>" +
          "<div class='handoff-actions'><button type='button' class='btn-link' id='btn-roi-back-setup'>← 回看摆机或 5 场剧本</button></div>";
        bindReceiptClicks(rDs);
        var backBtn = byId("btn-roi-back-setup");
        if (backBtn) {
          backBtn.addEventListener("click", function () { setSetupStage("placement"); });
        }
      }
    }

    // 2. Tab 2 Receipt: only show when samples exist or Step 1 has saved BedROI
    var rSc = byId("receipt-scene");
    if (rSc) {
      var showScRec = state.sceneSamples.length > 0 || cfgCnt > 0;
      rSc.classList.toggle("hidden", !showScRec);
      if (showScRec) {
        var curDsCfg = state.currentSample && state.currentSample.bed_roi ? "已叠加第 1 步床位蓝虚线" : ("第 1 步已录入床位 " + cfgCnt + "/" + trainCnt + " 批");
        rSc.innerHTML =
          "<div class='handoff-left'><span class='handoff-label'>上一步成果</span>" +
          makeReceiptPill(curDsCfg, cfgCnt > 0 || Boolean(state.currentSample && state.currentSample.bed_roi), "datasets", "回去修改床位") +
          makeReceiptPill("待涂画面 " + scTot + " 张（" + scNpz + " 张含 6ch）", scTot > 0, "datasets", "去第 1 步挑更多画面") +
          makeReceiptPill("已核验 " + scVer + "/" + scTot + " 张", scVer > 0, "", "") +
          "</div>" +
          "<div class='handoff-actions'><button type='button' class='btn-link' data-jump-tab='datasets'>← 回 1. 改床位或挑帧</button></div>";
        bindReceiptClicks(rSc);
      }
    }

    // 3. Tab 3 Receipt: only show when train datasets exist
    var rAct = byId("receipt-action");
    if (rAct) {
      var showActRec = trainCnt > 0;
      rAct.classList.toggle("hidden", !showActRec);
      if (showActRec) {
        rAct.innerHTML =
          "<div class='handoff-left'><span class='handoff-label'>前置成果</span>" +
          makeReceiptPill("1. 床位已设 " + cfgCnt + "/" + trainCnt + " 批", cfgCnt > 0, "datasets", "回去改床位") +
          makeReceiptPill("2. 人床已核验 " + scVer + " 张", scVer > 0, "scene", "回去补涂人床") +
          makeReceiptPill("本步已标 " + actDs + " 批 · " + actSeg + " 姿势 · " + actEv + " 事件", actDs > 0, "", "") +
          "</div>" +
          "<div class='handoff-actions'><button type='button' class='btn-link' data-jump-tab='scene'>← 回 2. 涂抹人床</button></div>";
        bindReceiptClicks(rAct);
      }
    }

    // 4. Tab 4 Receipt (Ingredients inventory from Steps 1~3)
    var rTr = byId("receipt-train");
    if (rTr) {
      rTr.innerHTML =
        "<div class='handoff-left'><span class='handoff-label'>训练前已录入成果</span>" +
        makeReceiptPill("1. 床位：" + cfgCnt + "/" + trainCnt + " 批", cfgCnt > 0, "datasets", "点击回第 1 步") +
        makeReceiptPill("2. 人床画面：" + scVer + " 张已核验", scVer > 0, "scene", "点击回第 2 步") +
        makeReceiptPill("3. 动作区间：" + actDs + " 批（" + actSeg + " 姿势 · " + actEv + " 事件）", actDs > 0, "action", "点击回第 3 步") +
        "</div>" +
        "<div class='handoff-actions'><button type='button' class='btn-link' data-jump-tab='eval'>去 5. 查看考试单 →</button></div>";
      bindReceiptClicks(rTr);
    }

    // 5. Tab 5 Receipt: only show when candidate models or reports exist
    var rEv = byId("receipt-eval");
    if (rEv) {
      var showEvRec = Boolean(cm.has_scene || cm.has_action || exps.length > 0);
      rEv.classList.toggle("hidden", !showEvRec);
      if (showEvRec) {
        rEv.innerHTML =
          "<div class='handoff-left'><span class='handoff-label'>第 4 步模型成果</span>" +
          makeReceiptPill("识人识床新模型：" + (cm.has_scene ? "已生成" : "未训练"), Boolean(cm.has_scene), "train", "去第 4 步训练") +
          makeReceiptPill("动作跌倒新模型：" + (cm.has_action ? "已生成" : "未训练"), Boolean(cm.has_action), "train", "去第 4 步训练") +
          makeReceiptPill("考试记录：" + exps.length + " 份", exps.length > 0, "train", "去第 4 步发起考试") +
          "</div>" +
          "<div class='handoff-actions'><button type='button' class='btn-link' data-jump-tab='train'>← 回 4. 重训或重考</button></div>";
        bindReceiptClicks(rEv);
      }
    }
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
    closeTermPopover();
    state.currentTab = name;
    document.querySelectorAll(".tab-btn").forEach(function (b) {
      b.classList.toggle("active", b.getAttribute("data-tab") === name);
    });
    document.querySelectorAll(".tab-panel").forEach(function (p) {
      p.classList.toggle("active", p.id === "tab-" + name);
    });
    renderMissionBanner();
    renderAllReceipts();
    if (name !== "datasets" || state.onboarding.stage !== "record") {
      stopLivePoll();
    }
    if (name === "mission") {
      loadMissions();
    } else if (name === "datasets") {
      if (state.onboarding.stage === "record") {
        loadLiveStatus();
      }
    } else if (name === "scene") {
      loadSceneSamplesList();
    } else if (name === "eval") {
      loadExperiments();
    } else if (name === "train") {
      loadJobs();
    }
  }

  // ---------------- TAB 0: COACH WIZARD ----------------
  function loadMissions() {
    return apiJson("api/missions").then(function (d) {
      state.missionTemplates = d.templates || [];
      state.missions = d.missions || [];
      state.activeMission = d.active_mission || null;
      renderMissionSidebar();
      renderMissionMain();
      renderMissionBanner();
      renderAllReceipts();
    }).catch(function () {});
  }

  function renderMissionSidebar() {
    var box = byId("mission-list");
    if (!box) return;
    box.innerHTML = "";
    if (!state.missions.length) {
      box.innerHTML =
        "<div class='empty-box'>" +
        "<div class='empty-box-title'>还没有训练计划</div>" +
        "<div>点击右侧按钮，教练会自动带你按 5 步完成微调。</div>" +
        "</div>";
      return;
    }
    state.missions.forEach(function (ms) {
      var isAct = state.activeMission && state.activeMission.mission_id === ms.mission_id;
      var el = document.createElement("div");
      el.className = "list-item" + (isAct ? " active" : "");
      el.innerHTML =
        "<div><div><strong>" + esc(ms.name) + "</strong></div>" +
        "<div class='muted mono'>已完成 " + ms.completed_steps + " / " + ms.total_steps + " 步</div></div>" +
        "<span class='badge " + (ms.progress_pct >= 100 ? "badge-done" : "badge-ok") + "'>" + ms.progress_pct + "%</span>";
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
      var tmeta = TEMPLATE_META[tpl.id] || {};
      var card = document.createElement("div");
      card.className = "template-card" + (state.selectedTemplateId === tpl.id ? " active" : "");

      var termsHtml = (tmeta.terms || []).map(function (tk) {
        var g = TERM_GLOSSARY[tk];
        if (!g) return "";
        return "<button type='button' class='term-chip' data-term='" + esc(tk) + "'>" + esc(g.term) + "<i>?</i></button>";
      }).join("");

      card.innerHTML =
        (tmeta.img ? "<img class='template-card-visual' src='" + esc(tmeta.img) + "' alt='" + esc(tpl.title) + "' />" : "") +
        "<div class='template-card-head'><strong>" + esc(tpl.title) + "</strong><span class='badge badge-ok'>" + esc(tpl.badge) + "</span></div>" +
        "<div class='muted'>" + esc(tmeta.short || tpl.description) + "</div>" +
        "<div class='template-card-foot'>" +
          "<span class='muted'>共 " + tpl.steps.length + " 步 · " + esc(tpl.duration_hint) + "</span>" +
          "<span class='template-terms'>" + termsHtml + "</span>" +
        "</div>";
      card.addEventListener("click", function () {
        state.selectedTemplateId = tpl.id;
        renderTemplatePicker();
      });
      grid.appendChild(card);
    });

    var dsBox = byId("ms-new-datasets");
    if (!dsBox) return;
    dsBox.innerHTML = "";
    var trainDatasets = state.datasets.filter(function (ds) { return !ds.is_holdout; });
    var createBtn = byId("btn-create-mission");
    var actionsRow = byId("wizard-actions-row");

    if (!trainDatasets.length) {
      if (actionsRow) actionsRow.classList.add("hidden");
      if (createBtn) createBtn.disabled = true;
      var emptyDiv = document.createElement("div");
      emptyDiv.className = "start-empty-box";
      emptyDiv.innerHTML =
        "<div class='start-empty-info'>" +
          "<div><strong>第 1 步：照图放床摆机，再原地点击按钮录好 5 段素材</strong></div>" +
          "<div class='muted' style='margin:0'>如果你已有录好的素材或想用本机样例，也可以直接点一键选用。</div>" +
        "</div>" +
        "<div class='btn-row'>" +
          "<button type='button' class='btn btn-sm' id='btn-ms-open-import'>已有录像？一键选用</button>" +
          "<button type='button' class='btn btn-primary' id='btn-ms-start-place'>开始第 1 步：照图放床并摆机 →</button>" +
        "</div>";
      dsBox.appendChild(emptyDiv);

      var startPlaceBtn = byId("btn-ms-start-place");
      if (startPlaceBtn) {
        startPlaceBtn.addEventListener("click", function () {
          setSetupStage("placement");
          activateTab("datasets");
        });
      }
      var openImportBtn = byId("btn-ms-open-import");
      if (openImportBtn) {
        openImportBtn.addEventListener("click", function () {
          setSetupStage("import");
          activateTab("datasets");
        });
      }
      return;
    }

    if (actionsRow) actionsRow.classList.remove("hidden");
    if (createBtn) {
      createBtn.disabled = false;
      createBtn.textContent = state.selectedTemplateId === "baseline_audit_only"
        ? "开始体检：进入摸底核对 →"
        : "开始教练带练：进入第 1 步 →";
    }
    trainDatasets.forEach(function (ds) {
      var lbl = document.createElement("label");
      lbl.className = "ds-check-pill";
      var cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = ds.name;
      cb.checked = true;
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(ds.name + "（" + ds.frame_count + " 帧）"));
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
    toast("已为你切换到：" + step.title);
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
      toast(shouldSkip ? "已本轮跳过这一步" : "已恢复这一步");
      loadMissions();
    }).catch(function (e) { toast(e.message, true); });
  }

  function renderMissionMain() {
    var wiz = byId("mission-wizard-card");
    var det = byId("mission-detail-card");
    var shell = byId("mission-shell");
    var sidebar = byId("mission-sidebar");
    if (!wiz || !det) return;

    var showWizard = state.showCreateMission || !state.activeMission;
    var hasMissions = state.missions.length > 0;
    var showSide = !showWizard || (hasMissions && state.showHistorySidebar);

    if (shell) shell.classList.toggle("centered-mode", !showSide);
    if (sidebar) sidebar.classList.toggle("hidden", !showSide);

    wiz.classList.toggle("hidden", !showWizard);
    det.classList.toggle("hidden", showWizard);
    byId("btn-cancel-new-mission").classList.toggle("hidden", !state.activeMission);

    var histBtn = byId("btn-toggle-history");
    if (histBtn) {
      histBtn.classList.toggle("hidden", !(showWizard && hasMissions));
      var badge = byId("mission-count-badge");
      if (badge) badge.textContent = String(state.missions.length);
    }

    var newBtn = byId("btn-open-new-mission");
    if (newBtn) newBtn.classList.toggle("btn-soft-primary", !showWizard);

    if (showWizard) {
      renderTemplatePicker();
      return;
    }

    var ms = state.activeMission;
    byId("ms-detail-title").textContent = ms.name + "（进度 " + ms.progress_pct + "%）";
    byId("ms-detail-meta").textContent =
      "模式：" + ms.template_title + " · 选用录像：" +
      (ms.target_datasets && ms.target_datasets.length ? ms.target_datasets.join("、") : "全部训练录像");
    byId("btn-ms-delete").classList.remove("hidden");
    byId("ms-progress-fill").style.width = ms.progress_pct + "%";

    var spot = byId("ms-spotlight");
    var spotImg = byId("ms-spot-img");
    spot.classList.remove("hidden");
    if (ms.next_step) {
      spot.classList.remove("done");
      if (spotImg) {
        var sv = STEP_VISUALS[ms.next_step.id];
        if (sv) {
          spotImg.src = sv;
          spotImg.alt = ms.next_step.title;
          spotImg.classList.remove("hidden");
        } else {
          spotImg.classList.add("hidden");
        }
      }
      byId("ms-spot-badge").textContent = "教练聚焦 · 第 " + ms.next_step.index + " / " + ms.total_steps + " 步";
      byId("ms-spot-title").textContent = ms.next_step.title;
      byId("ms-spot-why").textContent = "为什么做：" + ms.next_step.why;
      byId("ms-spot-how").textContent = "怎么操作：" + ms.next_step.how;
      byId("ms-spot-metric").textContent = "当前进度：" + ms.next_step.metric_text;
      var goBtn = byId("btn-spot-go");
      goBtn.textContent = ms.next_step.cta_label + " →";
      goBtn.onclick = function () { jumpToGuidedStep(ms.next_step); };
    } else {
      spot.classList.add("done");
      if (spotImg) {
        spotImg.src = "static/assets/card_baseline_audit.svg";
        spotImg.alt = "全部完成";
        spotImg.classList.remove("hidden");
      }
      byId("ms-spot-badge").textContent = "全部完成";
      byId("ms-spot-title").textContent = "太棒了，这一轮微调已全部完成！";
      byId("ms-spot-why").textContent = "所有步骤都已达成。你可以新建下一轮微调计划，或到「5. 考试与上线」复查对比图。";
      byId("ms-spot-how").textContent = "";
      byId("ms-spot-metric").textContent = "总进度 " + ms.completed_steps + " / " + ms.total_steps + " 步 (100%)";
      var doneBtn = byId("btn-spot-go");
      doneBtn.textContent = "+ 开启新一轮计划";
      doneBtn.onclick = function () {
        state.showCreateMission = true;
        renderMissionMain();
      };
    }

    var stepper = byId("mission-stepper");
    stepper.innerHTML = "";
    (ms.steps || []).forEach(function (st) {
      var isCurrent = ms.next_step && ms.next_step.id === st.id;
      var card = document.createElement("div");
      card.className = "step-card " + (isCurrent ? "in_progress" : st.status);
      var statusLabel = st.status === "done"
        ? "已完成"
        : (st.status === "in_progress" ? "进行中" : (st.status === "skipped" ? "已跳过" : "待开始"));
      var badgeCls = st.status === "done"
        ? "badge-done"
        : (st.status === "in_progress" || isCurrent ? "badge-ok" : (st.status === "skipped" ? "badge-muted" : "badge-warn"));

      var subLine = isCurrent ? st.how : st.why;
      var leftHtml =
        "<div style='flex:1; min-width:240px'>" +
        "<div class='step-title-row'><span class='step-num'>" + st.index + "</span><strong>" + esc(st.title) + "</strong>" +
        "<span class='badge " + badgeCls + "'>" + statusLabel + "</span>" +
        "<span class='muted'>" + esc(st.metric_text) + "</span></div>" +
        "<div class='muted' style='margin-top:3px'>" + esc(subLine) + "</div>" +
        "</div>";

      var rightDiv = document.createElement("div");
      rightDiv.className = "btn-row";
      var goB = document.createElement("button");
      goB.className = "btn btn-sm " + (isCurrent ? "btn-soft-primary" : "");
      goB.textContent = st.cta_label;
      goB.addEventListener("click", function () { jumpToGuidedStep(st); });
      rightDiv.appendChild(goB);
      if (st.can_skip && st.status !== "done") {
        var skB = document.createElement("button");
        skB.className = "btn btn-sm";
        skB.textContent = st.status === "skipped" ? "恢复" : "跳过";
        skB.addEventListener("click", function () { toggleSkipStep(st.id, st.status !== "skipped"); });
        rightDiv.appendChild(skB);
      }
      card.innerHTML = leftHtml;
      card.appendChild(rightDiv);
      stepper.appendChild(card);
    });
  }

  function renderMissionBanner() {
    // Keep top double-banner hidden because per-tab .handoff-strip already provides receipts + back/next guidance
    var bar = byId("mission-guide-bar");
    if (bar) bar.classList.add("hidden");
  }

  function initMissionEvents() {
    document.querySelectorAll(".journey-step").forEach(function (card) {
      card.addEventListener("click", function (e) {
        if (e.target.closest && e.target.closest(".term-chip")) return;
        var tab = card.getAttribute("data-journey-tab");
        if (tab) activateTab(tab);
      });
      card.addEventListener("keydown", function (e) {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          var tab = card.getAttribute("data-journey-tab");
          if (tab) activateTab(tab);
        }
      });
    });

    byId("btn-open-new-mission").addEventListener("click", function () {
      state.showCreateMission = true;
      state.showHistorySidebar = false;
      renderMissionMain();
    });
    byId("btn-cancel-new-mission").addEventListener("click", function () {
      state.showCreateMission = false;
      renderMissionMain();
    });
    var histBtn = byId("btn-toggle-history");
    if (histBtn) {
      histBtn.addEventListener("click", function () {
        state.showHistorySidebar = !state.showHistorySidebar;
        renderMissionMain();
      });
    }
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
          toast("已删除该训练计划");
          loadMissions();
        }).catch(function (e) { toast(e.message, true); });
    });
    byId("btn-create-mission").addEventListener("click", function () {
      var dsChecks = document.querySelectorAll("#ms-new-datasets input[type='checkbox']:checked");
      var chosen = [];
      dsChecks.forEach(function (c) { chosen.push(c.value); });
      if (!chosen.length) {
        toast("请先准备并勾选至少 1 批训练录像", true);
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
      }).then(function (d) {
        state.showCreateMission = false;
        byId("ms-new-name").value = "";
        loadMissions();
        if (d.mission && d.mission.next_step) {
          jumpToGuidedStep(d.mission.next_step);
        } else {
          toast("教练已为你生成分步计划，按提示开始吧！");
        }
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  function loadOverview() {
    return apiJson("api/overview").then(function (d) {
      state.overview = d;
      state.researchRoot = d.research_root || "";
      var hintPath = getTrainBatchesPathHint();
      var pathEl = byId("ds-empty-path");
      if (pathEl) pathEl.textContent = hintPath;
      var gatePathEl = byId("ds-gate-path");
      if (gatePathEl) gatePathEl.textContent = hintPath;

      var pDs = byId("pill-datasets");
      if (pDs) pDs.textContent = "训练录像 " + d.datasets.train_count + " 批 · 考试集 " + d.datasets.holdout_count + " 批";
      var pSc = byId("pill-scene");
      if (pSc) pSc.textContent = "画面核验 " + d.annotations.scene_verified + " / " + d.annotations.scene_total + " 张";
      var pAct = byId("pill-action");
      if (pAct) pAct.textContent = "动作标注 " + d.annotations.action_datasets.length + " 批";

      var pJob = byId("pill-job");
      if (pJob) {
        if (d.active_job) {
          var jLabel = JOB_TYPE_CN[d.active_job.job_type] || d.active_job.job_type;
          pJob.textContent = "正在执行：" + jLabel;
          pJob.classList.remove("hidden");
          if (!state.activeJobId) watchJob(d.active_job.job_id);
        } else {
          pJob.classList.add("hidden");
        }
      }
      renderAllReceipts();
    }).catch(function () {});
  }

  // ---------------- LIGHTBOX ZOOM ----------------
  function openLightbox(src, title, caption) {
    var lb = byId("media-lightbox");
    if (!lb || !src) return;
    byId("lb-img").src = src;
    byId("lb-title").textContent = title || "示意图放大查看";
    byId("lb-caption").textContent = caption || "";
    lb.classList.remove("hidden");
  }

  function closeLightbox() {
    var lb = byId("media-lightbox");
    if (lb) lb.classList.add("hidden");
  }

  function initLightbox() {
    var closeBtn = byId("btn-lb-close");
    if (closeBtn) closeBtn.addEventListener("click", closeLightbox);
    var lb = byId("media-lightbox");
    if (lb) {
      lb.addEventListener("click", function (e) {
        if (e.target === lb) closeLightbox();
      });
    }
    window.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeLightbox();
    });
  }

  // ---------------- TAB 1: PLACEMENT -> IN-PAGE LIVE STUDIO -> IMPORT -> BEDROI ----------------
  function getFocusScriptIds() {
    var set = {};
    if (!state.onboarding.hasDeviation) return set;
    (state.onboarding.deviations || []).forEach(function (devId) {
      var adv = DEVIATION_ADVICE[devId];
      if (adv && adv.focusScripts) {
        adv.focusScripts.forEach(function (sid) { set[sid] = true; });
      }
    });
    return set;
  }

  function setSetupStage(stage) {
    if (stage === "roi" && !state.datasets.length) {
      stage = "import";
    }
    state.onboarding.stage = stage;
    saveOnboardingState();

    var pEl = byId("setup-stage-placement");
    var rEl = byId("setup-stage-record");
    var impEl = byId("setup-stage-import");
    var roiEl = byId("datasets-work-view");
    if (pEl) pEl.classList.toggle("hidden", stage !== "placement");
    if (rEl) rEl.classList.toggle("hidden", stage !== "record");
    if (impEl) impEl.classList.toggle("hidden", stage !== "import");
    if (roiEl) roiEl.classList.toggle("hidden", stage !== "roi");

    if (stage !== "record") {
      stopLivePoll();
    }

    renderSetupStepper();
    if (stage === "placement") renderPlacementStage();
    if (stage === "record") {
      renderRecordStage();
      loadLiveStatus();
    }
    if (stage === "import") loadLocalSources();
  }

  function renderSetupStepper() {
    var cur = state.onboarding.stage || "placement";
    var normalizedCur = cur === "import" ? "roi" : cur;
    var hasDs = state.datasets.length > 0;
    var done1 = Boolean(state.onboarding.confirmed);
    var done2 = Object.keys(state.onboarding.scriptsDone || {}).some(function (k) {
      return Boolean(state.onboarding.scriptsDone[k]);
    }) || hasDs;
    var done3 = hasDs && state.datasets.some(function (d) { return !d.is_holdout && d.has_config; });

    document.querySelectorAll(".mini-step-btn").forEach(function (btn) {
      var st = btn.getAttribute("data-setup-stage");
      btn.classList.toggle("active", st === normalizedCur);
      var isDone = (st === "placement" && done1) || (st === "record" && done2) || (st === "roi" && done3);
      btn.classList.toggle("done", Boolean(isDone && st !== normalizedCur));
    });
  }

  function renderPlacementStage() {
    var ob = state.onboarding;
    var guide = MOUNT_GUIDES[ob.mountChoice] || MOUNT_GUIDES.head_wall;

    document.querySelectorAll("[data-place-mount]").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-place-mount") === ob.mountChoice);
    });

    var devDiagram = ob.hasDeviation && state.activeDevPreview && DEVIATION_DIAGRAMS[state.activeDevPreview];
    var activeImg = devDiagram ? devDiagram.img : guide.img;
    var activeCaption = devDiagram ? devDiagram.caption : guide.caption;
    var activeSpecs = devDiagram ? devDiagram.specs : guide.specs;

    var imgEl = byId("placement-diagram-img");
    var capEl = byId("placement-diagram-caption");
    if (imgEl) {
      imgEl.src = activeImg;
      imgEl.alt = devDiagram ? "位置偏差补救蓝图" : (guide.label + " 放床与设备摆放图");
    }
    if (capEl) capEl.textContent = activeCaption;

    var specEl = byId("placement-spec-bar");
    if (specEl) {
      specEl.innerHTML = (activeSpecs || []).map(function (sp) {
        return "<span class='spec-chip'>" + esc(sp.k) + " <b>" + esc(sp.v) + "</b></span>";
      }).join("");
    }

    var rulesEl = byId("place-rules-list");
    if (rulesEl) {
      rulesEl.innerHTML = guide.rules.map(function (r) {
        return "<li class='rail-step-item'><span class='rule-badge'>" + esc(r.badge) + "</span><span>" + r.html + "</span></li>";
      }).join("");
    }

    var pill = byId("place-status-pill");
    if (pill) {
      pill.classList.remove("is-saved", "is-dirty");
      if (ob.confirmed && ob.hasDeviation && ob.deviations.length) {
        pill.textContent = "● 已记 " + ob.deviations.length + " 项偏差";
        pill.classList.add("is-dirty");
      } else if (ob.confirmed) {
        pill.textContent = "✓ 已按标准摆好";
        pill.classList.add("is-saved");
      } else {
        pill.textContent = "待确认摆机";
      }
    }

    // In-place toggle right rail between Standard Rules and Deviation Coach
    var normalRail = byId("place-normal-rail");
    var devRail = byId("place-dev-rail");
    if (normalRail) normalRail.classList.toggle("hidden", ob.hasDeviation);
    if (devRail) devRail.classList.toggle("hidden", !ob.hasDeviation);

    document.querySelectorAll(".dev-chip").forEach(function (chip) {
      var id = chip.getAttribute("data-dev");
      chip.classList.toggle("active", ob.deviations.indexOf(id) >= 0);
    });

    renderDeviationAdvice();
  }

  function renderDeviationAdvice() {
    var box = byId("deviation-advice-box");
    if (!box) return;
    var devs = state.onboarding.deviations || [];
    if (!devs.length) {
      box.innerHTML = "<div class='muted' style='margin:0'>点选上面情况（可多选），左图和这里会立刻给出补救方案。</div>";
      return;
    }
    box.innerHTML = devs.map(function (id) {
      var adv = DEVIATION_ADVICE[id];
      if (!adv) return "";
      return "<div><strong>▸ " + esc(adv.label) + "：</strong>" + esc(adv.fix) + "</div>";
    }).join("");
  }

  // ---------------- STAGE 1B LIVE CAPTURE & STUDIO UI ----------------
  function stopLivePoll() {
    if (state.livePollTimer) {
      clearInterval(state.livePollTimer);
      state.livePollTimer = null;
    }
  }

  function ensureLivePoll() {
    if (state.livePollTimer) return;
    pollLiveFrame();
    state.livePollTimer = setInterval(pollLiveFrame, 420);
  }

  function loadLiveStatus() {
    return apiJson("api/live/status").then(function (st) {
      state.liveStatus = st;
      renderLiveControls();
      if (state.liveViewMode === "live" || (st.recorder && st.recorder.active)) {
        ensureLivePoll();
      }
    }).catch(function () {});
  }

  function pollLiveFrame() {
    if (state.currentTab !== "datasets" || state.onboarding.stage !== "record") {
      stopLivePoll();
      return;
    }
    apiJson("api/live/frame").then(function (d) {
      state.liveStatus = d.status;
      renderLiveControls();
      var img = byId("live-thermal-img");
      var empty = byId("live-empty-state");
      var bar = byId("live-telemetry-bar");
      if (d.has_frame && d.image_base64) {
        if (img) {
          img.src = d.image_base64;
          img.classList.remove("hidden");
        }
        if (empty) empty.classList.add("hidden");
        if (bar) {
          var fps = d.status && d.status.stream ? d.status.stream.rx_fps : 0;
          bar.innerHTML =
            "<span class='spec-chip'>温度 <b>" + esc(d.min_c) + "~" + esc(d.max_c) + "°C</b></span>" +
            "<span class='spec-chip'>帧号 <b>#" + esc(d.frame_counter) + "</b></span>" +
            "<span class='spec-chip'>速率 <b>" + esc(fps) + " fps</b></span>";
          bar.classList.remove("hidden");
        }
      } else {
        if (img) img.classList.add("hidden");
        if (empty) empty.classList.remove("hidden");
        if (bar) bar.classList.add("hidden");
        var ss = d.status && d.status.stream ? d.status.stream : {};
        var et = byId("live-empty-title");
        var es = byId("live-empty-sub");
        if (et && es) {
          if (ss.stream_state === "idle") {
            et.textContent = "等待开启实时热像画面";
            es.textContent = "点下方「连接并预览」，或直接点右侧红色「就在这里开始录制」。";
          } else {
            et.textContent = "正在拉取设备 " + ((d.status && d.status.device_id) || "") + " 实时流...";
            es.textContent = ss.last_error ? ("状态：" + ss.last_error) : "请保持设备开机并连网，稍候几秒自动出图。";
          }
        }
      }
      if (state.liveViewMode !== "live" && !(d.status && d.status.recorder && d.status.recorder.active)) {
        stopLivePoll();
      }
    }).catch(function () {});
  }

  function renderLiveControls() {
    var st = state.liveStatus;
    if (!st) return;

    var devSel = byId("live-device-select");
    if (devSel && st.devices) {
      var prev = devSel.value;
      if (devSel.options.length !== st.devices.length) {
        devSel.innerHTML = "";
        st.devices.forEach(function (dv) {
          var opt = document.createElement("option");
          opt.value = dv;
          opt.textContent = dv;
          devSel.appendChild(opt);
        });
      }
      devSel.value = st.device_id || prev || st.devices[0];
    }

    var srcSel = byId("live-source-select");
    if (srcSel && st.source) srcSel.value = st.source;

    var rec = st.recorder || {};
    var stream = st.stream || {};
    var isRec = Boolean(rec.active);

    var connPill = byId("live-conn-pill");
    if (connPill) {
      connPill.classList.remove("is-saved", "is-dirty");
      if (isRec) {
        connPill.textContent = "● 正在录制 " + (rec.frame_count || 0) + "帧";
        connPill.classList.add("is-dirty");
      } else if (stream.connected) {
        connPill.textContent = "✓ 实时在线";
        connPill.classList.add("is-saved");
      } else if (stream.stream_state && stream.stream_state !== "idle") {
        connPill.textContent = "连接中...";
      } else {
        connPill.textContent = "就绪";
      }
    }

    var liveBadge = byId("rec-live-badge");
    if (liveBadge) {
      liveBadge.classList.toggle("hidden", !isRec);
      if (isRec) {
        liveBadge.textContent = "● REC " + (rec.duration_s || 0).toFixed(1) + "s · " + (rec.frame_count || 0) + " 帧";
      }
    }

    var recBtn = byId("btn-live-rec-toggle");
    if (recBtn) {
      recBtn.classList.toggle("is-recording", isRec);
      recBtn.textContent = isRec
        ? ("■ 停止并保存（" + (rec.duration_s || 0).toFixed(1) + "s · " + (rec.frame_count || 0) + " 帧）")
        : "● 就在这里开始录制";
    }
    if (devSel) devSel.disabled = isRec;
    if (srcSel) srcSel.disabled = isRec;
  }

  function setLiveViewMode(mode) {
    state.liveViewMode = mode === "live" ? "live" : "guide";
    var gBtn = byId("btn-view-guide");
    var lBtn = byId("btn-view-live");
    var scImg = byId("slide-scene-img");
    var livePane = byId("live-preview-pane");
    var zBtn = byId("btn-zoom-scene");

    var isLive = state.liveViewMode === "live";
    if (gBtn) gBtn.classList.toggle("active", !isLive);
    if (lBtn) lBtn.classList.toggle("active", isLive);
    if (scImg) scImg.classList.toggle("hidden", isLive);
    if (livePane) livePane.classList.toggle("hidden", !isLive);
    if (zBtn) zBtn.classList.toggle("hidden", isLive);

    if (isLive) {
      ensureLivePoll();
    } else if (!(state.liveStatus && state.liveStatus.recorder && state.liveStatus.recorder.active)) {
      stopLivePoll();
    }
  }

  function renderRecordStage() {
    var ob = state.onboarding;
    var idx = clamp(ob.slideIndex || 0, 0, RECORD_SCRIPTS.length - 1);
    ob.slideIndex = idx;
    var sc = RECORD_SCRIPTS[idx];
    var focusIds = getFocusScriptIds();
    var isFocus = Boolean(focusIds[sc.id]);

    var backBtn = byId("btn-rec-back-place");
    if (backBtn) {
      var guide = MOUNT_GUIDES[ob.mountChoice] || MOUNT_GUIDES.head_wall;
      var devCount = ob.hasDeviation ? (ob.deviations || []).length : 0;
      backBtn.classList.toggle("is-warn", devCount > 0);
      backBtn.textContent = devCount > 0
        ? ("⚠ 已记 " + devCount + " 项偏差 · 修改")
        : ("✓ 摆机：" + guide.label + " · 修改");
    }

    var tabsBox = byId("slide-tabs");
    if (tabsBox) {
      tabsBox.innerHTML = "";
      RECORD_SCRIPTS.forEach(function (item, i) {
        var btn = document.createElement("button");
        btn.type = "button";
        var isDone = Boolean(ob.scriptsDone && ob.scriptsDone[item.id]);
        var hasFocus = Boolean(focusIds[item.id]);
        btn.className = "slide-tab-btn" + (i === idx ? " active" : "") + (isDone ? " is-done" : "");
        btn.innerHTML =
          (isDone ? "<span>✓</span>" : "") +
          "<span>" + esc(item.shortLabel) + "</span>" +
          (hasFocus ? "<span class='slide-focus-dot' title='按你的摆放偏差，这场重点关注'></span>" : "");
        btn.addEventListener("click", function () {
          state.onboarding.slideIndex = i;
          saveOnboardingState();
          renderRecordStage();
        });
        tabsBox.appendChild(btn);
      });
    }

    var imgEl = byId("slide-scene-img");
    if (imgEl) {
      imgEl.src = sc.img;
      imgEl.alt = sc.title;
    }
    var titleEl = byId("slide-title");
    if (titleEl) titleEl.textContent = sc.title;
    var durEl = byId("slide-duration");
    if (durEl) durEl.textContent = sc.duration;

    var fBanner = byId("slide-focus-banner");
    if (fBanner) {
      fBanner.classList.toggle("hidden", !isFocus);
      if (isFocus) fBanner.textContent = "教练提醒：" + sc.focusNote;
    }

    var cuesEl = byId("slide-cues");
    if (cuesEl) {
      cuesEl.innerHTML = sc.cues.map(function (c, ci) {
        return "<li class='cue-item'>" +
          "<span class='cue-num'>" + (ci + 1) + "</span>" +
          "<div><div class='cue-head'>" + esc(c.head) + "</div><div class='cue-detail'>" + esc(c.detail) + "</div></div>" +
          "</li>";
      }).join("");
    }

    var receiptEl = byId("slide-rec-receipt");
    var recSaved = state.lastRecordedByScene[sc.id];
    if (receiptEl) {
      if (recSaved) {
        receiptEl.textContent = "✓ 本场已录入：" + recSaved.session_id + "（" + recSaved.frame_count + " 帧）";
        receiptEl.classList.remove("hidden");
      } else {
        receiptEl.classList.add("hidden");
      }
    }

    var prevBtn = byId("btn-slide-prev");
    if (prevBtn) prevBtn.disabled = idx === 0;

    var nextBtn = byId("btn-slide-next");
    if (nextBtn) {
      nextBtn.textContent = idx < RECORD_SCRIPTS.length - 1
        ? ("下一场 (" + (idx + 2) + "/5) →")
        : (state.datasets.length ? "去框定床位 →" : "去选用已录素材 →");
    }

    renderLiveControls();
  }

  function loadLocalSources() {
    var listEl = byId("local-sources-list");
    var cntEl = byId("local-sources-count");
    if (cntEl) cntEl.textContent = "正在扫描...";
    return apiJson("api/local-sources").then(function (d) {
      state.localSources = d.sources || [];
      renderImportStage();
    }).catch(function (e) {
      if (listEl) {
        listEl.innerHTML = "<div class='empty-box'>扫描失败：" + esc(e.message) + "</div>";
      }
      if (cntEl) cntEl.textContent = "扫描失败";
    });
  }

  function renderImportStage() {
    var ob = state.onboarding;
    var recBtn = byId("import-stage-receipt");
    if (recBtn) {
      var doneCnt = RECORD_SCRIPTS.filter(function (sc) {
        return Boolean(ob.scriptsDone && ob.scriptsDone[sc.id]);
      }).length;
      recBtn.textContent = "已打卡 " + doneCnt + "/5 场 · 回看剧本";
    }

    var sources = state.localSources || [];
    var cntEl = byId("local-sources-count");
    if (cntEl) cntEl.textContent = "发现 " + sources.length + " 批可用录像";

    var listEl = byId("local-sources-list");
    if (!listEl) return;
    listEl.innerHTML = "";
    if (!sources.length) {
      listEl.innerHTML =
        "<div class='empty-box'>" +
        "<div class='empty-box-title'>本机还没有录制好的会话</div>" +
        "<div>请先点左侧「去采集台录制 ↗」录 1 段素材，或回上一步照剧本录制。</div>" +
        "</div>";
      return;
    }

    sources.forEach(function (src) {
      var row = document.createElement("div");
      row.className = "local-source-row";
      var bucketBadgeCls = src.source_bucket === "recordings" ? "badge-ok" : "badge-muted";
      row.innerHTML =
        "<div class='local-source-meta'>" +
          "<div class='local-source-title'>" + esc(src.name) + "</div>" +
          "<div class='local-source-sub'>" +
            "<span class='badge " + bucketBadgeCls + "'>" + esc(src.source_label) + "</span>" +
            "<span>" + esc(src.frame_count) + " 帧</span>" +
          "</div>" +
        "</div>";

      var actBtn = document.createElement("button");
      actBtn.type = "button";
      if (src.already_imported) {
        actBtn.className = "btn btn-sm btn-soft-primary";
        actBtn.textContent = "✓ 已导入，去框床 →";
        actBtn.addEventListener("click", function () {
          loadDatasets().then(function () {
            selectDataset(src.name);
            setSetupStage("roi");
          });
        });
      } else {
        actBtn.className = "btn btn-sm btn-primary";
        actBtn.textContent = "一键导入并框床 →";
        actBtn.addEventListener("click", function () {
          actBtn.disabled = true;
          actBtn.textContent = "正在导入...";
          apiJson("api/local-sources/import", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_bucket: src.source_bucket, name: src.name })
          }).then(function (res) {
            toast("已导入 " + res.dataset + "（" + res.frame_count + " 帧），进入框定床位！");
            loadOverview();
            return loadDatasets().then(function () {
              selectDataset(res.dataset);
              setSetupStage("roi");
              loadMissions();
            });
          }).catch(function (e) {
            actBtn.disabled = false;
            actBtn.textContent = "一键导入并框床 →";
            toast(e.message, true);
          });
        });
      }
      row.appendChild(actBtn);
      listEl.appendChild(row);
    });
  }

  function syncMountCards(mode) {
    var m = mode === "side_angled" ? "side_angled" : "top_down";
    var sel = byId("cfg-mount-mode");
    if (sel) sel.value = m;
    document.querySelectorAll(".mount-card").forEach(function (card) {
      card.classList.toggle("active", card.getAttribute("data-mount") === m);
    });
  }

  function loadDatasets() {
    return apiJson("api/datasets").then(function (d) {
      state.datasets = d.datasets || [];
      var hasDatasets = state.datasets.length > 0;
      if (hasDatasets) {
        if (state.onboarding.stage !== "placement" && state.onboarding.stage !== "record" && state.onboarding.stage !== "import") {
          setSetupStage("roi");
        } else if (state.onboarding.stage === "placement" && !state.onboarding.confirmed) {
          setSetupStage("roi");
        } else {
          setSetupStage(state.onboarding.stage);
        }
      } else {
        var target = state.onboarding.stage === "import" ? "import" : (state.onboarding.confirmed ? "record" : "placement");
        setSetupStage(target);
      }

      renderDatasetList();
      populateDatasetSelects();
      if (!state.selectedDataset && state.datasets.length) {
        selectDataset(state.datasets[0].name);
      } else if (!state.datasets.length) {
        state.selectedDataset = null;
        state.dsImage = null;
        updateDsEmptyOverlay();
        setDirtyState("ds", false, false);
      }
      renderTemplatePicker();
      renderAllReceipts();
    }).catch(function (e) { toast(e.message, true); });
  }

  function updateDsEmptyOverlay() {
    var ov = byId("ds-empty-overlay");
    if (!ov) return;
    ov.classList.toggle("hidden", Boolean(state.selectedDataset && state.dsImage));
  }

  function renderDatasetList() {
    var box = byId("dataset-list");
    box.innerHTML = "";
    if (!state.datasets.length) {
      box.innerHTML =
        "<div class='empty-box'>" +
        "<div class='empty-box-title'>暂无训练录像</div>" +
        "<div>请将录像批次目录放到 <code>" + esc(getTrainBatchesPathHint()) + "</code> 后点「重新扫描」。</div>" +
        "</div>";
      return;
    }
    state.datasets.forEach(function (ds) {
      var item = document.createElement("div");
      item.className = "list-item" + (state.selectedDataset === ds.name ? " active" : "");
      var badgeCls = ds.is_holdout ? "badge badge-holdout" : (ds.has_config ? "badge badge-done" : "badge badge-train");
      var badgeTxt = ds.is_holdout ? "考试集" : (ds.has_config ? "已设床位" : "待设床位");
      var mountTxt = MOUNT_CN[ds.config.mount_mode] || ds.config.mount_mode;
      item.innerHTML =
        "<div><div><strong>" + esc(ds.name) + "</strong></div>" +
        "<div class='muted'>" + ds.frame_count + " 帧 · " + esc(mountTxt) + "</div></div>" +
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
    sceneSel.innerHTML = "<option value=''>全部录像</option>";
    actSel.innerHTML = "";
    var trainCount = 0;
    state.datasets.forEach(function (ds) {
      if (ds.is_holdout) return;
      trainCount += 1;
      var o1 = document.createElement("option");
      o1.value = ds.name;
      o1.textContent = ds.name;
      sceneSel.appendChild(o1);

      var o2 = document.createElement("option");
      o2.value = ds.name;
      o2.textContent = ds.name + "（" + ds.frame_count + " 帧）";
      actSel.appendChild(o2);
    });
    var actGate = byId("action-gate-card");
    var actWork = byId("action-work-view");
    if (actGate) actGate.classList.toggle("hidden", trainCount > 0);
    if (actWork) actWork.classList.toggle("hidden", !(trainCount > 0));

    if (!trainCount) {
      var emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "暂无可用训练录像";
      actSel.appendChild(emptyOpt);
      state.actionDataset = null;
      state.actionData = null;
      updateActionEmptyOverlay();
      setDirtyState("action", false, false);
      renderActionLists();
    }
    if (prevS) sceneSel.value = prevS;
    if (prevA && trainCount) {
      actSel.value = prevA;
    } else if (trainCount && actSel.options.length) {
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

    var defaultMount = ds.config.mount_mode || "top_down";
    var defaultNotes = ds.config.notes || "";
    if (!ds.has_config && !ds.is_holdout && state.onboarding.confirmed) {
      defaultMount = state.onboarding.mountChoice === "top_down" ? "top_down" : "side_angled";
      if (!defaultNotes && state.onboarding.hasDeviation && state.onboarding.deviations.length) {
        defaultNotes = "摆机偏差：" + state.onboarding.deviations.map(function (id) {
          return DEVIATION_ADVICE[id] ? DEVIATION_ADVICE[id].label : id;
        }).join("；");
      }
    }
    syncMountCards(defaultMount);
    byId("cfg-device-profile").value = ds.config.device_profile || "fixed_dual_modal";
    byId("cfg-notes").value = defaultNotes;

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
    setDirtyState("ds", false, Boolean(ds.has_config));
    updateRoiSummary();
    state.dsFrameIdx = 0;
    loadDatasetFrame(0);
  }

  function updateRoiSummary() {
    if (!byId("cfg-roi-enabled").checked) {
      byId("cfg-roi-summary").value = "已关闭床位参考框";
    } else if (state.roiPoly.length >= 3) {
      byId("cfg-roi-summary").value = "多边形 (" + state.roiPoly.length + "点): " + JSON.stringify(state.roiPoly);
    } else if (state.roiDraftRect) {
      byId("cfg-roi-summary").value = "矩形: [" + state.roiDraftRect.join(", ") + "]";
    } else {
      byId("cfg-roi-summary").value = "尚未划定床位";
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
          updateDsEmptyOverlay();
          drawDsCanvas();
        };
        img.src = fr.image_base64;
      }).catch(function (e) { toast(e.message, true); });
  }

  function drawDsCanvas() {
    var cv = byId("ds-canvas");
    var ctx = cv.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#060911";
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
    document.querySelectorAll(".mini-step-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        setSetupStage(btn.getAttribute("data-setup-stage"));
      });
    });

    document.querySelectorAll("[data-place-mount]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        state.onboarding.mountChoice = btn.getAttribute("data-place-mount");
        state.activeDevPreview = null;
        saveOnboardingState();
        renderPlacementStage();
      });
    });

    var okPlaceBtn = byId("btn-placement-ok");
    if (okPlaceBtn) {
      okPlaceBtn.addEventListener("click", function () {
        state.onboarding.hasDeviation = false;
        state.onboarding.deviations = [];
        state.onboarding.confirmed = true;
        state.onboarding.slideIndex = 0;
        state.activeDevPreview = null;
        saveOnboardingState();
        toast("已确认摆机与放床位置，先看第 1 场怎么录");
        setSetupStage("record");
      });
    }

    var togDevBtn = byId("btn-placement-toggle-dev");
    if (togDevBtn) {
      togDevBtn.addEventListener("click", function () {
        state.onboarding.hasDeviation = true;
        saveOnboardingState();
        renderPlacementStage();
      });
    }
    var devBackBtn = byId("btn-dev-back");
    if (devBackBtn) {
      devBackBtn.addEventListener("click", function () {
        state.onboarding.hasDeviation = false;
        state.activeDevPreview = null;
        saveOnboardingState();
        renderPlacementStage();
      });
    }

    var zoomPlaceBtn = byId("btn-zoom-placement");
    var placeImgEl = byId("placement-diagram-img");
    function handleZoomPlace() {
      if (!placeImgEl) return;
      openLightbox(placeImgEl.src, placeImgEl.alt, byId("placement-diagram-caption") ? byId("placement-diagram-caption").textContent : "");
    }
    if (zoomPlaceBtn) zoomPlaceBtn.addEventListener("click", handleZoomPlace);
    if (placeImgEl) placeImgEl.addEventListener("click", handleZoomPlace);

    var zoomSceneBtn = byId("btn-zoom-scene");
    var sceneImgEl = byId("slide-scene-img");
    function handleZoomScene() {
      if (!sceneImgEl) return;
      openLightbox(sceneImgEl.src, byId("slide-title") ? byId("slide-title").textContent : "", "动作示范参考（关闭后可直接点右侧红色按钮开始录制）");
    }
    if (zoomSceneBtn) zoomSceneBtn.addEventListener("click", handleZoomScene);
    if (sceneImgEl) sceneImgEl.addEventListener("click", handleZoomScene);

    var viewGuideBtn = byId("btn-view-guide");
    var viewLiveBtn = byId("btn-view-live");
    if (viewGuideBtn) viewGuideBtn.addEventListener("click", function () { setLiveViewMode("guide"); });
    if (viewLiveBtn) {
      viewLiveBtn.addEventListener("click", function () {
        setLiveViewMode("live");
        var ss = state.liveStatus && state.liveStatus.stream;
        if (!ss || ss.stream_state === "idle") {
          var dv = byId("live-device-select") ? byId("live-device-select").value : "";
          var sr = byId("live-source-select") ? byId("live-source-select").value : "";
          apiJson("api/live/connect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ device_id: dv, source: sr })
          }).then(function (st) {
            state.liveStatus = st;
            renderLiveControls();
            ensureLivePoll();
          }).catch(function (e) { toast(e.message, true); });
        }
      });
    }

    var connectNowBtn = byId("btn-live-connect-now");
    if (connectNowBtn) {
      connectNowBtn.addEventListener("click", function () {
        var dv = byId("live-device-select") ? byId("live-device-select").value : "";
        var sr = byId("live-source-select") ? byId("live-source-select").value : "";
        apiJson("api/live/connect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ device_id: dv, source: sr })
        }).then(function (st) {
          state.liveStatus = st;
          renderLiveControls();
          ensureLivePoll();
          toast("已开始连接设备实时画面：" + st.device_id);
        }).catch(function (e) { toast(e.message, true); });
      });
    }

    var devSel = byId("live-device-select");
    var srcSel = byId("live-source-select");
    function onLiveSourceChange() {
      var dv = devSel ? devSel.value : "";
      var sr = srcSel ? srcSel.value : "";
      apiJson("api/live/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device_id: dv, source: sr })
      }).then(function (st) {
        state.liveStatus = st;
        renderLiveControls();
        if (state.liveViewMode === "live") ensureLivePoll();
      }).catch(function (e) { toast(e.message, true); });
    }
    if (devSel) devSel.addEventListener("change", onLiveSourceChange);
    if (srcSel) srcSel.addEventListener("change", onLiveSourceChange);

    var recToggleBtn = byId("btn-live-rec-toggle");
    if (recToggleBtn) {
      recToggleBtn.addEventListener("click", function () {
        var isRec = Boolean(state.liveStatus && state.liveStatus.recorder && state.liveStatus.recorder.active);
        var sc = RECORD_SCRIPTS[clamp(state.onboarding.slideIndex || 0, 0, RECORD_SCRIPTS.length - 1)];
        recToggleBtn.disabled = true;
        if (!isRec) {
          var dv = devSel ? devSel.value : "";
          var sr = srcSel ? srcSel.value : "";
          apiJson("api/live/record/start", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ device_id: dv, scene_id: sc.id, source: sr })
          }).then(function (res) {
            state.liveStatus = res.status;
            renderLiveControls();
            ensureLivePoll();
            toast("已开始原地录制「" + sc.shortLabel + "」，演完后再点一次停止保存");
          }).catch(function (e) {
            toast(e.message, true);
          }).finally(function () {
            recToggleBtn.disabled = false;
          });
        } else {
          apiJson("api/live/record/stop", { method: "POST" }).then(function (res) {
            state.liveStatus = res.status;
            var rec = res.recorder || {};
            if (rec.discarded_empty || !(rec.frame_count > 0)) {
              toast("尚未收到热像帧（0 帧），已自动清理空目录；请先确认设备在线出图后再录。", true);
            } else {
              state.lastRecordedByScene[sc.id] = rec;
              state.onboarding.scriptsDone[sc.id] = true;
              saveOnboardingState();
              toast("录制完成！已直接保存到训练区：" + rec.session_id + "（" + rec.frame_count + " 帧）");
              loadOverview();
              loadDatasets();
              loadMissions();
            }
            renderRecordStage();
          }).catch(function (e) {
            toast(e.message, true);
          }).finally(function () {
            recToggleBtn.disabled = false;
          });
        }
      });
    }

    var importBackLiveBtn = byId("btn-import-back-live");
    if (importBackLiveBtn) {
      importBackLiveBtn.addEventListener("click", function () { setSetupStage("record"); });
    }

    document.querySelectorAll(".dev-chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        var devId = chip.getAttribute("data-dev");
        var list = state.onboarding.deviations || [];
        var idx = list.indexOf(devId);
        if (idx >= 0) {
          list.splice(idx, 1);
          if (state.activeDevPreview === devId) state.activeDevPreview = null;
        } else {
          list.push(devId);
          if (DEVIATION_DIAGRAMS[devId]) state.activeDevPreview = devId;
        }
        state.onboarding.deviations = list;
        state.onboarding.hasDeviation = true;
        saveOnboardingState();
        renderPlacementStage();
      });
    });

    var devNextBtn = byId("btn-placement-dev-next");
    if (devNextBtn) {
      devNextBtn.addEventListener("click", function () {
        state.onboarding.confirmed = true;
        state.onboarding.slideIndex = 0;
        saveOnboardingState();
        toast("已记下位置偏差，已为你标出重点录制场次");
        setSetupStage("record");
      });
    }

    var backPlaceBtn = byId("btn-rec-back-place");
    if (backPlaceBtn) {
      backPlaceBtn.addEventListener("click", function () { setSetupStage("placement"); });
    }
    var skipImportBtn = byId("btn-skip-to-import");
    if (skipImportBtn) {
      skipImportBtn.addEventListener("click", function () { setSetupStage("import"); });
    }
    var slidePrevBtn = byId("btn-slide-prev");
    if (slidePrevBtn) {
      slidePrevBtn.addEventListener("click", function () {
        var cur = clamp(state.onboarding.slideIndex || 0, 0, RECORD_SCRIPTS.length - 1);
        if (cur > 0) {
          state.onboarding.slideIndex = cur - 1;
          saveOnboardingState();
          renderRecordStage();
        }
      });
    }
    var slideSkipBtn = byId("btn-slide-skip");
    if (slideSkipBtn) {
      slideSkipBtn.addEventListener("click", function () {
        var cur = clamp(state.onboarding.slideIndex || 0, 0, RECORD_SCRIPTS.length - 1);
        if (cur < RECORD_SCRIPTS.length - 1) {
          state.onboarding.slideIndex = cur + 1;
          saveOnboardingState();
          renderRecordStage();
        } else {
          setSetupStage("import");
        }
      });
    }
    var slideNextBtn = byId("btn-slide-next");
    if (slideNextBtn) {
      slideNextBtn.addEventListener("click", function () {
        var cur = clamp(state.onboarding.slideIndex || 0, 0, RECORD_SCRIPTS.length - 1);
        var sc = RECORD_SCRIPTS[cur];
        state.onboarding.scriptsDone[sc.id] = true;
        if (cur < RECORD_SCRIPTS.length - 1) {
          state.onboarding.slideIndex = cur + 1;
          saveOnboardingState();
          renderRecordStage();
        } else {
          saveOnboardingState();
          setSetupStage(state.datasets.length ? "roi" : "import");
        }
      });
    }

    var importRecBtn = byId("import-stage-receipt");
    if (importRecBtn) {
      importRecBtn.addEventListener("click", function () { setSetupStage("record"); });
    }
    var scanLocalBtn = byId("btn-scan-local-sources");
    if (scanLocalBtn) {
      scanLocalBtn.addEventListener("click", function () {
        loadLocalSources().then(function () {
          toast("已刷新：发现 " + (state.localSources || []).length + " 批可导入录像");
        });
      });
    }
    var openImportMoreBtn = byId("btn-open-import-more");
    if (openImportMoreBtn) {
      openImportMoreBtn.addEventListener("click", function () { setSetupStage("import"); });
    }

    var gateCopy = byId("btn-ds-copy-path");
    if (gateCopy) {
      gateCopy.addEventListener("click", function () {
        copyTextToClipboard(getTrainBatchesPathHint()).then(function () {
          toast("已复制录像文件夹路径");
        });
      });
    }
    var gateRescan = byId("btn-ds-gate-rescan");
    if (gateRescan) {
      gateRescan.addEventListener("click", function () {
        loadOverview();
        loadDatasets().then(function () {
          if (state.datasets.length) {
            setSetupStage("roi");
            toast("已扫描到 " + state.datasets.length + " 批录像，开始预览并框出床位吧！");
          } else {
            toast("暂未扫描到录像，请确认录好的会话文件夹已放入上方路径", true);
          }
        });
      });
    }
    byId("btn-refresh-datasets").addEventListener("click", function () {
      loadOverview();
      loadDatasets();
    });

    document.querySelectorAll(".mount-card").forEach(function (card) {
      card.addEventListener("click", function () {
        var mode = card.getAttribute("data-mount");
        syncMountCards(mode);
        if (state.selectedDataset) setDirtyState("ds", true, false);
      });
    });

    byId("cfg-device-profile").addEventListener("change", function () {
      if (state.selectedDataset) setDirtyState("ds", true, false);
    });
    byId("cfg-notes").addEventListener("input", function () {
      if (state.selectedDataset) setDirtyState("ds", true, false);
    });
    byId("cfg-roi-enabled").addEventListener("change", function () {
      updateRoiSummary();
      if (state.selectedDataset) setDirtyState("ds", true, false);
    });

    byId("ds-frame-slider").addEventListener("input", function (e) {
      loadDatasetFrame(parseInt(e.target.value, 10) || 0);
    });
    byId("ds-prev-frame").addEventListener("click", function () {
      loadDatasetFrame(Math.max(0, state.dsFrameIdx - 10));
    });
    byId("ds-next-frame").addEventListener("click", function () {
      loadDatasetFrame(Math.min(state.dsFrameTotal - 1, state.dsFrameIdx + 10));
    });
    byId("btn-clear-roi-poly").addEventListener("click", function () {
      state.roiPoly = [];
      state.roiDraftRect = null;
      updateRoiSummary();
      if (state.selectedDataset) setDirtyState("ds", true, false);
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
        setDirtyState("ds", true, false);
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
      setDirtyState("ds", true, false);
    });
    window.addEventListener("mouseup", function () {
      state.dragStart = null;
    });

    byId("btn-inspect-health").addEventListener("click", function () {
      if (!state.selectedDataset) {
        toast("请先从左侧选择一段录像", true);
        return;
      }
      byId("ds-health-box").textContent = "正在体检录像完整性与画面底噪，请稍候...";
      apiJson("api/datasets/" + encodeURIComponent(state.selectedDataset) + "/health")
        .then(function (d) {
          var h = d.health;
          byId("ds-health-box").textContent =
            "体检结果：" + h.status + " | 总帧数：" + h.total_frames + "（抽检 " + h.sampled_frames + " 帧）\n" +
            "异常丢帧：" + h.crc_fail_count + " 帧 | 温度范围：" + h.min_c + "~" + h.max_c + "°C（中位 " + h.p50_c + "°C）\n" +
            "画面底噪：" + h.noise_c + "°C（" + h.noise_grade + "） " + (h.noise_note || "");
        }).catch(function (e) { toast(e.message, true); });
    });

    byId("btn-save-config").addEventListener("click", function () {
      if (!state.selectedDataset) {
        toast("请先选择一段录像", true);
        return;
      }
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
        setDirtyState("ds", false, true);
        toast("床位与机位设置已录入，下一步可自动挑关键画面");
        loadOverview();
        loadDatasets();
        loadMissions();
      }).catch(function (e) { toast(e.message, true); });
    });

    byId("btn-extract-keyframes").addEventListener("click", function () {
      if (!state.selectedDataset) {
        toast("请先选择一段录像", true);
        return;
      }
      var cnt = parseInt(byId("extract-count").value, 10) || 30;
      toast("正在为你挑选关键画面...");
      apiJson("api/datasets/" + encodeURIComponent(state.selectedDataset) + "/extract-keyframes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ count: cnt, strategy: "combined" })
      }).then(function (d) {
        toast("已挑出 " + d.result.extracted_count + " 张关键画面，已自动带入第 2 步！");
        loadOverview();
        loadMissions();
        activateTab("scene");
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  // ---------------- TAB 2: SCENE ANNOTATOR ----------------
  function updateSceneEmptyOverlay() {
    var ov = byId("scene-empty-overlay");
    if (!ov) return;
    ov.classList.toggle("hidden", Boolean(state.currentSample));
  }

  function loadSceneSamplesList() {
    var ds = byId("scene-filter-ds").value;
    var url = "api/scene/samples" + (ds ? "?dataset=" + encodeURIComponent(ds) : "");
    apiJson(url).then(function (d) {
      state.sceneSamples = d.samples || [];
      var hasSamples = state.sceneSamples.length > 0;
      var scGate = byId("scene-gate-card");
      var scWork = byId("scene-work-view");
      if (scGate) scGate.classList.toggle("hidden", hasSamples);
      if (scWork) scWork.classList.toggle("hidden", !hasSamples);

      renderSceneSamplesList();
      if (!state.currentSample && hasSamples) {
        openSceneSample(state.sceneSamples[0].sample_id);
      } else if (!hasSamples) {
        state.currentSample = null;
        updateSceneEmptyOverlay();
        setDirtyState("scene", false, false);
      }
      renderAllReceipts();
    }).catch(function (e) { toast(e.message, true); });
  }

  function renderSceneSamplesList() {
    var filterStatus = byId("scene-filter-status").value;
    var box = byId("scene-sample-list");
    box.innerHTML = "";
    var visible = state.sceneSamples.filter(function (s) {
      return !filterStatus || s.status === filterStatus;
    });
    if (!visible.length) {
      box.innerHTML =
        "<div class='empty-box'>" +
        "<div class='empty-box-title'>暂无待核验画面</div>" +
        "<div>请先去「1. 摆机与录框」导入录像并点「自动挑关键画面」，就会出现在这里。</div>" +
        "</div>";
      return;
    }
    visible.forEach(function (s) {
      var el = document.createElement("div");
      var isCur = state.currentSample && state.currentSample.sample_id === s.sample_id;
      el.className = "list-item" + (isCur ? " active" : "");
      var badge = s.verified
        ? "<span class='badge badge-done'>已核验</span>"
        : "<span class='badge badge-warn'>待核验</span>";
      el.innerHTML =
        "<div><div class='mono'>" + esc(s.sample_id) + "</div>" +
        "<div class='muted'>人数：" + s.instance_count + " · " + (s.has_features_npz ? "完整特征已就绪" : "普通画面") + "</div></div>" +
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
      updateSceneEmptyOverlay();
      setDirtyState("scene", false, Boolean(s.meta.verified));
      byId("scene-current-title").textContent = s.sample_id;
      byId("scene-current-meta").textContent =
        "所属录像：" + s.dataset + " · 第 " + s.meta.frame_idx + " 帧 · " +
        (s.meta.verified ? "已核验" : "待核验");
      renderSceneSamplesList();
      renderAllReceipts();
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

    var roi = state.currentSample ? state.currentSample.bed_roi : null;
    if (roi) {
      ctx.strokeStyle = "rgba(56,189,248,0.65)";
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
      ctx.fillText("人" + (idx + 1) + "中心", inst.cx * SCALE + 10, inst.cy * SCALE);
      ctx.fillText("人" + (idx + 1) + "头", inst.hx * SCALE + 10, inst.hy * SCALE);
    });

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

    if (state.hoverPt && state.brushTool === "brush") {
      ctx.strokeStyle = "rgba(255,255,255,0.75)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(state.hoverPt.x * SCALE + 2, state.hoverPt.y * SCALE + 2, state.brushRadius * SCALE, 0, Math.PI * 2);
      ctx.stroke();
    }

    var instTxt = state.instances.length
      ? state.instances.map(function (it, i) {
          return "人" + (i + 1) + " 中心(" + it.cx + "," + it.cy + ") 头(" + it.hx + "," + it.hy + ")";
        }).join(" · ")
      : "当前未标注人物点位";
    byId("scene-inst-summary").textContent =
      instTxt + " · 多边形双击或按 Enter 闭合 · Ctrl+S 保存";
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
    setDirtyState("scene", true, false);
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
    setDirtyState("scene", true, false);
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
    setDirtyState("scene", true, false);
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
    setDirtyState("scene", true, false);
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
      setDirtyState("scene", false, true);
      toast("已保存并录入核验：" + state.currentSample.sample_id);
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
    toast("太好了，当前筛选的画面已全部核验完成！");
  }

  function initSceneEvents() {
    byId("btn-refresh-scene").addEventListener("click", loadSceneSamplesList);
    var scGateGo = byId("btn-scene-gate-go");
    if (scGateGo) {
      scGateGo.addEventListener("click", function () { activateTab("datasets"); });
    }
    var goExt = byId("btn-scene-go-extract");
    if (goExt) {
      goExt.addEventListener("click", function () { activateTab("datasets"); });
    }
    byId("scene-filter-ds").addEventListener("change", loadSceneSamplesList);
    byId("scene-filter-status").addEventListener("change", renderSceneSamplesList);
    byId("btn-scene-undo").addEventListener("click", function () {
      if (!state.undoStack.length) return;
      state.maskBytes = state.undoStack.pop();
      redrawMaskLayer();
      setDirtyState("scene", true, false);
    });
    byId("btn-scene-clear-inst").addEventListener("click", function () {
      state.instances = [];
      redrawSceneUiLayer();
      if (state.currentSample) setDirtyState("scene", true, false);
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
      var val = parseInt(e.target.value, 10) || 50;
      state.maskAlpha = val / 100.0;
      var lbl = byId("scene-alpha-val");
      if (lbl) lbl.textContent = val + "%";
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
      if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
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
          setDirtyState("scene", true, false);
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
  function updateActionEmptyOverlay() {
    var ov = byId("action-empty-overlay");
    if (!ov) return;
    ov.classList.toggle("hidden", Boolean(state.actionDataset && state.actionImage));
  }

  function loadActionForDataset(dsName) {
    if (!dsName) {
      state.actionDataset = null;
      state.actionData = null;
      state.actionImage = null;
      updateActionEmptyOverlay();
      setDirtyState("action", false, false);
      return;
    }
    state.actionDataset = dsName;
    apiJson("api/action/annotations/" + encodeURIComponent(dsName)).then(function (d) {
      state.actionData = d.annotation;
      var hasAny = Boolean(
        (d.annotation.posture_segments && d.annotation.posture_segments.length) ||
        (d.annotation.event_markers && d.annotation.event_markers.length)
      );
      setDirtyState("action", false, hasAny);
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
          state.actionImage = img;
          updateActionEmptyOverlay();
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
      div.style.borderRadius = "3px";
      div.style.background = colors[seg.label] || "#64748b";
      div.style.opacity = "0.82";
      div.title = (POSTURE_CN[seg.label] || seg.label) + " [" + seg.start_frame + "-" + seg.end_frame + "]";
      bar.appendChild(div);
    });

    state.actionData.event_markers.forEach(function (ev) {
      var mk = document.createElement("div");
      mk.style.position = "absolute";
      mk.style.left = (ev.frame / total) * 100 + "%";
      mk.style.top = "0px";
      mk.style.width = "3px";
      mk.style.height = "30px";
      mk.style.background = "#f59e0b";
      mk.title = (EVENT_CN[ev.event] || ev.event) + " @" + ev.frame;
      bar.appendChild(mk);
    });

    var playhead = document.createElement("div");
    playhead.style.position = "absolute";
    playhead.style.left = (state.actionFrameIdx / total) * 100 + "%";
    playhead.style.top = "0";
    playhead.style.width = "2px";
    playhead.style.height = "30px";
    playhead.style.background = "#fff";
    bar.appendChild(playhead);
  }

  function renderActionLists() {
    var segBox = byId("action-segments-list");
    var evBox = byId("action-events-list");
    var chkBox = byId("sop-checklist-box");

    if (!state.actionData) {
      segBox.innerHTML = "<div class='empty-box'>暂无姿势区间，可从左侧添加。</div>";
      evBox.innerHTML = "<div class='empty-box'>暂无事件标记，可切到「打事件点」标记。</div>";
      chkBox.innerHTML = "<div class='muted'>请先选择一段训练录像。</div>";
      renderActionTimelineBar();
      return;
    }

    segBox.innerHTML = "";
    if (!state.actionData.posture_segments.length) {
      segBox.innerHTML = "<div class='empty-box'>尚未添加姿势区间。</div>";
    } else {
      state.actionData.posture_segments.forEach(function (seg, idx) {
        var item = document.createElement("div");
        item.className = "list-item";
        var labelCn = POSTURE_CN[seg.label] || seg.label;
        item.innerHTML =
          "<span>" + esc(labelCn) + " <span class='mono muted'>(" + seg.start_frame + "-" + seg.end_frame + "帧)</span></span>" +
          "<button class='btn btn-sm btn-danger'>删</button>";
        item.querySelector("span").addEventListener("click", function () { loadActionFrame(seg.start_frame); });
        item.querySelector("button").addEventListener("click", function () {
          state.actionData.posture_segments.splice(idx, 1);
          setDirtyState("action", true, false);
          renderActionLists();
        });
        segBox.appendChild(item);
      });
    }

    evBox.innerHTML = "";
    if (!state.actionData.event_markers.length) {
      evBox.innerHTML = "<div class='empty-box'>尚未添加摔倒/护理事件点。</div>";
    } else {
      state.actionData.event_markers.forEach(function (ev, idx) {
        var item = document.createElement("div");
        item.className = "list-item";
        var evCn = EVENT_CN[ev.event] || ev.event;
        item.innerHTML =
          "<span>" + esc(evCn) + " <span class='mono muted'>@" + ev.frame + "帧</span></span>" +
          "<button class='btn btn-sm btn-danger'>删</button>";
        item.querySelector("span").addEventListener("click", function () { loadActionFrame(ev.frame); });
        item.querySelector("button").addEventListener("click", function () {
          state.actionData.event_markers.splice(idx, 1);
          setDirtyState("action", true, false);
          renderActionLists();
        });
        evBox.appendChild(item);
      });
    }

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
        setDirtyState("action", true, false);
      });
      lbl.appendChild(cb);
      lbl.appendChild(document.createTextNode(c.label));
      chkBox.appendChild(lbl);
    });
    renderActionTimelineBar();
  }

  function initActionEvents() {
    document.querySelectorAll(".seg-tab-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var target = btn.getAttribute("data-seg");
        document.querySelectorAll(".seg-tab-btn").forEach(function (b) {
          b.classList.toggle("active", b === btn);
        });
        document.querySelectorAll(".seg-panel").forEach(function (p) {
          p.classList.toggle("active", p.id === "seg-panel-" + target);
        });
      });
    });

    var actGateGo = byId("btn-action-gate-go");
    if (actGateGo) {
      actGateGo.addEventListener("click", function () { activateTab("datasets"); });
    }
    var goDs = byId("btn-action-go-datasets");
    if (goDs) {
      goDs.addEventListener("click", function () { activateTab("datasets"); });
    }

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
      if (!state.actionData) {
        toast("请先选择一段训练录像", true);
        return;
      }
      var s = parseInt(byId("act-seg-start").value, 10) || 0;
      var e = parseInt(byId("act-seg-end").value, 10) || 0;
      if (e < s) { toast("结束帧必须大于或等于开始帧", true); return; }
      state.actionData.posture_segments.push({
        start_frame: s,
        end_frame: e,
        label: byId("act-seg-label").value,
        track_id: parseInt(byId("act-seg-tid").value, 10) || 0
      });
      setDirtyState("action", true, false);
      renderActionLists();
    });
    byId("btn-add-event").addEventListener("click", function () {
      if (!state.actionData) {
        toast("请先选择一段训练录像", true);
        return;
      }
      var f = parseInt(byId("act-ev-frame").value, 10);
      if (isNaN(f)) f = state.actionFrameIdx;
      byId("act-ev-frame").value = String(state.actionFrameIdx);
      state.actionData.event_markers.push({
        frame: state.actionFrameIdx,
        event: byId("act-ev-type").value,
        track_id: parseInt(byId("act-seg-tid").value, 10) || 0,
        window_radius: parseInt(byId("act-ev-rad").value, 10) || 8
      });
      setDirtyState("action", true, false);
      renderActionLists();
    });
    byId("btn-scan-tracks").addEventListener("click", function () {
      if (!state.actionDataset) {
        toast("请先选择一段训练录像", true);
        return;
      }
      byId("action-tracks-box").textContent = "正在扫描录像中出现的人物编号...";
      apiJson("api/action/tracks/" + encodeURIComponent(state.actionDataset) + "?max_frames=600")
        .then(function (d) {
          var trs = d.summary.tracks || [];
          byId("action-tracks-box").textContent = trs.length
            ? trs.map(function (t) { return "人物 #" + t.track_id + ": 第 " + t.first_frame + "~" + t.last_frame + " 帧 (" + t.count + "帧)"; }).join("\n")
            : "前 600 帧未检测到稳定追踪目标（使用默认编号 1 即可）";
        }).catch(function (e) { toast(e.message, true); });
    });
    byId("btn-save-action").addEventListener("click", function () {
      if (!state.actionDataset || !state.actionData) {
        toast("请先选择一段训练录像", true);
        return;
      }
      apiJson("api/action/annotations/" + encodeURIComponent(state.actionDataset), {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.actionData)
      }).then(function () {
        setDirtyState("action", false, true);
        toast("这段录像的动作标注已保存录入");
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
      var label = JOB_TYPE_CN[d.job.job_type] || d.job.job_type;
      toast("已启动后台任务：" + label);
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
      var jobs = d.jobs || [];
      if (!jobs.length) {
        box.innerHTML =
          "<div class='empty-box'>" +
          "<div class='empty-box-title'>还没有运行记录</div>" +
          "<div>点击上方第 1、2 步训练按钮后，这里会列出每次训练的状态和详情。</div>" +
          "</div>";
        return;
      }
      jobs.forEach(function (j) {
        var el = document.createElement("div");
        el.className = "list-item" + (state.activeJobId === j.job_id ? " active" : "");
        var jTitle = JOB_TYPE_CN[j.job_type] || j.job_type;
        var stTitle = JOB_STATUS_CN[j.status] || j.status;
        var stBadge = j.status === "succeeded"
          ? "badge-done"
          : (j.status === "failed" ? "badge-holdout" : "badge-warn");
        el.innerHTML =
          "<div><div><strong>" + esc(jTitle) + "</strong></div>" +
          "<div class='muted mono'>" + esc(j.job_id) + "</div></div>" +
          "<span class='badge " + stBadge + "'>" + esc(stTitle) + "</span>";
        el.addEventListener("click", function () { watchJob(j.job_id); });
        box.appendChild(el);
      });
    }).catch(function () {});
  }

  function watchJob(jobId) {
    state.activeJobId = jobId;
    state.lastLogLine = 0;
    byId("job-log-view").textContent = "";
    byId("job-log-title").textContent = "实时运行进度 · " + jobId;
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
              toast("全面考试评测完成，快去「5. 考试与上线」看成绩单吧！");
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
      if (!state.activeJobId) {
        toast("当前没有正在运行的任务", true);
        return;
      }
      apiJson("api/jobs/" + encodeURIComponent(state.activeJobId) + "/cancel", { method: "POST" })
        .then(function () { toast("已发送停止指令"); loadJobs(); })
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
      var emptyState = byId("eval-empty-state");
      var reportShell = byId("eval-report-shell");
      var toolbar = byId("eval-toolbar");
      var reportBody = byId("eval-report-body");

      if (!state.experiments.length) {
        var placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "暂无考试记录";
        sel.appendChild(placeholder);
        state.currentReport = null;
        if (emptyState) emptyState.classList.remove("hidden");
        if (reportShell) reportShell.classList.add("hidden");
        if (toolbar) toolbar.classList.add("hidden");
        if (reportBody) reportBody.classList.add("hidden");
        updatePublishBtn();
        renderAllReceipts();
        return;
      }

      if (emptyState) emptyState.classList.add("hidden");
      if (reportShell) reportShell.classList.remove("hidden");
      if (toolbar) toolbar.classList.remove("hidden");
      if (reportBody) reportBody.classList.remove("hidden");
      state.experiments.forEach(function (ex) {
        var opt = document.createElement("option");
        opt.value = ex.exp_id;
        opt.textContent = ex.exp_id + (ex.auto_gates_passed ? " [体检通过]" : "");
        sel.appendChild(opt);
      });
      if (cur && state.experiments.some(function (e) { return e.exp_id === cur; })) {
        sel.value = cur;
      }
      if (sel.value) openExperiment(sel.value);
      renderAllReceipts();
    }).catch(function (e) { toast(e.message, true); });
  }

  function openExperiment(expId) {
    if (!expId) return;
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
      var statusLabel = GATE_STATUS_CN[g.status] || g.status;
      var badgeCls = g.passed ? "badge-done" : (g.status === "pending_human" ? "badge-warn" : "badge-holdout");
      var card = document.createElement("div");
      card.className = "gate-card " + cls;
      card.innerHTML =
        "<div class='btn-row' style='justify-content:space-between'><strong>" + esc(g.title) + "</strong>" +
        "<span class='badge " + badgeCls + "'>" + esc(statusLabel) + "</span></div>" +
        "<div class='muted' style='margin-top:6px'>" + esc(g.summary || "") + "</div>";
      grid.appendChild(card);
    });

    var cb = byId("eval-human-confirm");
    cb.checked = humanPassed;
    updatePublishBtn();

    var tbody = byId("eval-metrics-table").querySelector("tbody");
    tbody.innerHTML = "";
    (rep.dataset_runs || []).forEach(function (r) {
      var tr = document.createElement("tr");
      var mountLabel = MOUNT_CN[r.mount_mode] || r.mount_mode;
      tr.innerHTML =
        "<td class='mono'>" + esc(r.dataset) + "</td>" +
        "<td>" + esc(mountLabel) + " / " + esc(r.device_profile) + "</td>" +
        "<td class='mono'>" + esc(r.active_backend) + "</td>" +
        "<td class='mono'>" + esc(r.frame_count) + "</td>" +
        "<td class='mono'>" + esc(r.median_ms) + "</td>" +
        "<td class='mono'>" + esc(r.p95_ms) + "</td>" +
        "<td class='mono'>" + esc(r.confirmed_falls_total) + "</td>" +
        "<td class='mono'>" + esc(r.bed_occupancy_pct) + "%</td>" +
        "<td class='mono'>" + esc(r.avg_bed_pixels) + "</td>" +
        "<td>" + (r.is_holdout ? "<span class='badge badge-holdout'>考试集(自动锁定)</span>" : "<span class='badge badge-train'>训练用</span>") + "</td>";
      tbody.appendChild(tr);
    });

    var gal = byId("eval-gallery");
    gal.innerHTML = "";
    var sheets = rep.contact_sheets || [];
    if (!sheets.length) {
      gal.innerHTML = "<div class='empty-box'>本次评测未生成视觉对比图组。</div>";
    } else {
      sheets.forEach(function (name) {
        var card = document.createElement("div");
        card.className = "sheet-card";
        card.innerHTML =
          "<div class='mono muted'>" + esc(name) + "</div>" +
          "<img src='api/experiments/" + encodeURIComponent(rep.exp_id) + "/files/" + encodeURIComponent(name) + "' alt='" + esc(name) + "' />";
        gal.appendChild(card);
      });
    }
  }

  function updatePublishBtn() {
    var autoOk = Boolean(state.currentReport && state.currentReport.auto_gates_passed);
    var humanOk = Boolean(byId("eval-human-confirm").checked);
    byId("btn-publish-models").disabled = !(autoOk && humanOk);
  }

  function initEvalEvents() {
    var goTrain = byId("btn-eval-go-train");
    if (goTrain) {
      goTrain.addEventListener("click", function () { activateTab("train"); });
    }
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
        toast("人工复核结论已保存");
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
        toast("正式发布成功！已同步更新至现场设备目录：" + (d.published.ts_models_dir || "code/ts + code/sanjia"));
      }).catch(function (e) { toast(e.message, true); });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    loadOnboardingState();
    initTermPopover();
    initLightbox();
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
