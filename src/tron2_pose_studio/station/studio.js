// Installed once per Viser client. UI and scene share a lifetime, including reconnects.
window.disposeStudio?.();
const lifecycle = new AbortController();
const ws = new WebSocket(config.endpoint);
const host = document.createElement("div");
host.id = "studio";
const css = document.createElement("style");
css.textContent = config.css;
document.head.append(css);
document.body.append(host);
window.disposeStudio = () => {
  lifecycle.abort();
  ws.close();
  host.remove();
  css.remove();
};
// Viser renders on demand. A movement step must use time since the key
// press, not the (possibly long) time since the previous scene render.
function guardCameraKeys(signal) {
  const movement = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE",
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
  const held = new Map();
  const capture = {capture:true, signal};
  let frame = 0, last = 0;
  function release(code) {
    const key = held.get(code);
    if (!key) return;
    clearTimeout(key.timer);
    held.delete(code);
    if (key.native) document.dispatchEvent(new KeyboardEvent("keyup", {code, bubbles:true}));
    if (!held.size) {
      cancelAnimationFrame(frame);
      frame = 0;
    }
  }
  function stop() {
    for (const code of held.keys()) release(code);
  }
  function move(now) {
    frame = 0;
    const control = window.__viserMutable?.cameraControl;
    if (!control?.enabled || now - last > 300 || document.hidden) return stop();
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    const axis = (a,b) => Number(held.has(a)) - Number(held.has(b));
    const x = axis("KeyD","KeyA"), y = axis("KeyW","KeyS"), z = axis("KeyE","KeyQ");
    const yaw = axis("ArrowRight","ArrowLeft"), pitch = axis("ArrowDown","ArrowUp");
    const step = 0.6 * dt / Math.max(1, Math.hypot(x,y,z));
    const angle = 50 * Math.PI / 180 * dt;
    if (x) control.truck(x * step, 0, false);
    if (y) control.forward(y * step, false);
    if (z) control.elevate(z * step, false);
    if (yaw || pitch) control.rotate(yaw * angle, pitch * angle, false);
    if (held.size) frame = requestAnimationFrame(move);
  }
  window.addEventListener("keydown", e => {
    if (e.key === "Escape" && held.size) {
      stop();
      e.stopImmediatePropagation();
      return;
    }
    const shortcut = e.metaKey || e.ctrlKey || e.altKey;
    if (shortcut || e.code === "KeyF") stop();
    if (!movement.has(e.code)) return;
    if (shortcut || (e.repeat && !held.has(e.code))) {
      e.stopImmediatePropagation();
      return;
    }
    if (e.target?.closest?.("input,select,textarea,[contenteditable=true]") ||
        host.querySelector("dialog:modal")) return;
    const control = window.__viserMutable?.cameraControl;
    const key = held.get(e.code) || {native:!control};
    clearTimeout(key.timer);
    // Renew on OS repeat. A dropped keyup must not cause endless motion.
    key.timer = setTimeout(() => release(e.code), e.repeat ? 350 : 900);
    held.set(e.code, key);
    if (key.native) return; // Older Viser clients handle motion themselves.
    e.preventDefault();
    e.stopImmediatePropagation();
    if (!frame) {
      // A quick tap can end before the first animation frame.
      const now = performance.now();
      last = now - 1000 / 60;
      move(now);
    }
  }, capture);
  window.addEventListener("keyup", e => release(e.code), capture);
  for (const name of ["blur", "pagehide", "pointercancel"])
    window.addEventListener(name, stop, {signal});
  document.addEventListener("visibilitychange", stop, {signal});
  document.addEventListener("focusin", e => {
    if (host.contains(e.target)) stop();
  }, capture);
  document.addEventListener("pointerdown", e => {
    if (e.target.closest?.("button, input, select, dialog")) stop();
  }, capture);
  signal.addEventListener("abort", stop, {once:true});
  return stop;
}
const stopCameraKeys = guardCameraKeys(lifecycle.signal);
ws.addEventListener("close", stopCameraKeys, {signal:lifecycle.signal});
document.title = "Tron2 GUI";
const get = (id) => host.querySelector("#" + id);
const all = (sel) => Array.from(host.querySelectorAll(sel));
const send = (key, value = null) => {
  const channel = {isaac:"motion", quickControl:"axes", switch:"source", table:"table"}[key];
  if (state?.sources && channel) {
    value = [state.sources.generation, channel, value];
    key = "device";
  }
  if (ws.readyState === 1) ws.send(JSON.stringify([key, value]));
};
const icons = {
  camera: "M3 7h4l2-3h6l2 3h4v13H3zM16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0",
  lock: "M5 10h14v11H5zM8 10V6a4 4 0 1 1 8 0v4M12 14v3",
  unlock: "M5 10h14v11H5zM8 10V6a4 4 0 1 1 8 0M12 14v3",
  prev: "M6 5v14m12-14L8 12l10 7z",
  nextFrame: "M18 5v14M6 5l10 7-10 7z",
  shuffle: "M3 6h3c5 0 7 12 12 12h3m-3-3 3 3-3 3M3 18h3c2 0 3-2 4-3m4-6c1-1 2-3 4-3h3m-3-3 3 3-3 3",
  repeat: "M4 10V7h15l-3-3m3 3-3 3M20 14v3H5l3 3m-3-3 3-3",
  chart: "M3 3v18h18M5 15l4-8 5 9 6-10",
  robot:
    "M4 21h13M7 21v-4l-3-6 6-7 8 3m-2 5 4-2 1-4-3-3M9 17h5l1 4M7 10a2 2 0 1 0-4 0 2 2 0 0 0 4 0M12 5a2 2 0 1 0-4 0 2 2 0 0 0 4 0",
  cube: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10",
  tune: "M3 6h6m4 0h8M3 12h10m4 0h4M3 18h3m4 0h11M9 4h4v4H9zM13 10h4v4h-4zM6 16h4v4H6z",
  move: "M12 2v20M2 12h20M9 5l3-3 3 3M19 9l3 3-3 3M9 19l3 3 3-3M5 9l-3 3 3 3",
  rotate: "M3 10a9 9 0 1 1 2 8M3 4v6h6",
  all: "M4 20 19 5m-7 0h7v7M4 9v11h11M10 20a6 6 0 0 0-6-6",
  hide: "M3 3l18 18M10 5c5-1 9 2 12 7l-3 4M5 6l-3 6q6 9 15 6",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  focus: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
  home: "M3 11 12 3l9 8M6 9v12h12V9M10 21v-8h4v8",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3q-1 0-1 2m0 3v.1",
  close: "M6 6l12 12M6 18 18 6",
  path: "M8 17h8a4 4 0 0 0 0-8H9a3 3 0 0 1 0-6h7M8 17a3 3 0 1 1-6 0 3 3 0 0 1 6 0M21 3a2 2 0 1 1-4 0 2 2 0 0 1 4 0",
  side: "M3 4h18v16H3zM14 4v16",
  sun: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l1 1m14 14 1 1M4 20l1-1M19 5l1-1",
  down: "M6 9l6 6 6-6",
  back: "M15 6l-6 6 6 6",
  next: "M9 6l6 6-6 6",
};
const icon = (name) =>
  name ? '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' + icons[name] + '"/></svg>' : "";
const bi = (label) => {
  const [zh, en] = label.split("|");
  return '<span class="bi">' + zh + (en ? "<small>" + en + "</small>" : "") + "</span>";
};
const button = (key, val, label, img = "", cls = "") =>
  '<button class="' +
  cls +
  '" data-key="' +
  key +
  '" data-val="' +
  val +
  '" title="' +
  label.replace("|", " · ") +
  '" aria-label="' +
  label.replace("|", " · ") +
  '">' +
  icon(img) +
  (cls.includes("square") ? "" : bi(label)) +
  "</button>";
const group = (key, list) => '<div class="seg">' + list.map((a) => button(key, ...a)).join("") + "</div>";
const square = (key, val, label, img) => button(key, val, label, img, "square");
const section = (name, unit = "") => "<h3>" + bi(name) + "<em>" + unit + "</em></h3>";
const joints = [
  "肩俯仰|Shoulder pitch",
  "肩横滚|Shoulder roll",
  "肩偏航|Shoulder yaw",
  "肘关节|Elbow",
  "腕偏航|Wrist yaw",
  "腕俯仰|Wrist pitch",
  "腕横滚|Wrist roll",
  "头俯仰|Head pitch",
  "头偏航|Head yaw",
];
const names = ["前后|Forward", "左右|Lateral", "高度|Height", "俯仰|Pitch", "偏航|Yaw", "横滚|Roll"];
const axes = ["X", "Y", "Z", "P", "Y", "R"];
const sources = {
  isaac: "仿真反馈|Isaac state",
  feedback: "反馈起点|Synced start",
  simulated: "模拟反馈|Simulated pose",
  frozen: "已冻结|Frozen start",
  ready: "准备姿态|Prepare",
  zero: "双臂零位|Zero",
  detour: "左臂绕行 · 重置为 2.8.7 准备姿态|Left detour · Reset to 2.8.7 Ready",
  park: "收臂姿态|Park pose",
  snapshot: "离线快照|Saved snapshot",
  edited: "示教姿态|Edited pose",
  ik: "逆解姿态|IK pose",
};
const profiles = {
  current: "当前限位|Current · 2.8.7",
  legacy: "旧版限位|Legacy · ±43°",
  custom: "自定义限位|Custom · Simulation",
};
const layers = {
  robot: "起始机器人|Start pose",
  ik: "逆解预览|IK preview",
  goal: "目标夹爪|Target gripper",
  table: "桌面|Table",
  grid: "网格|Grid · 5 cm",
  base: "基坐标轴|Base axes",
};
const statusLabels = {
  movep_same: "已在目标位姿|LimX · Already at target",
  movep_offline: "原厂规划服务不可用|LimX planner unavailable",
  movep_start: "原厂拒绝起点|LimX · Invalid start",
  movep_iterations: "MoveP 迭代 3000 次未收敛|MoveP · Iteration limit",
  movel_wrist: "超出腕部耦合限位|MoveL · Wrist limit",
  movel_position: "直线超出位置范围|MoveL · Position out of range",
  movel_tracking: "无法保持直线路径|MoveL · Path tolerance exceeded",
  movep_time: "原厂轨迹生成失败|LimX trajectory failed",
  movep_limit: "超出原厂限位|LimX joint limit",
  movep_rejected: "原厂拒绝目标|LimX rejected target",
  idle: "未规划|Not planned",
  joint_target: "指定关节 · 直接执行|Joint target · Direct MoveJ",
  syncing: "同步起点中|Syncing start",
  adjusting: "正在调节夹爪或头部|Adjusting gripper or head",
  solving: "正在求解|Solving inverse kinematics",
  preview: "终点无碰撞|Collision-free endpoint",
  ok: "已找到路径|Path found",
  collision: "存在碰撞|Collision detected",
  clear: "当前姿态无碰撞|Collision-free pose",
  bound: "超出臂展|Beyond arm span",
  endpoint_collision: "终点发生碰撞|Endpoint collision",
  no_ik: "未找到逆解|No IK solution found",
  invalid_start: "起点无效|Invalid start pose",
  timeout: "超时，路径未确定|Timed out · Path unknown",
  review_failed: "复核未通过|Path review failed",
  failed: "求解失败|Solver error",
  planning: "正在规划|Planning path",
};
const row = (
  key,
  i,
  label,
  axis,
  unit,
) => `<div class="row" id="${key}${i}" data-input="${key}" data-index="${i}">
<label for="${key}n${i}"><b>${axis}</b>${bi(label)}</label>
<button class="nudge" data-dir="-1" aria-label="减少 Decrease">−</button>
<input type="range" step="any" aria-label="${label.replace("|", " ")}">
<button class="nudge" data-dir="1" aria-label="增加 Increase">+</button>
<input id="${key}n${i}" type="number" step="any"><em>${unit}</em></div>`;
const sideButtons = group("side", [
  ["left", "左臂|Left arm"],
  ["right", "右臂|Right arm"],
]);
const legends =
  '<div class="legend">' +
  ["起点|Start", "目标|Target", "逆解|IK preview"].map((x) => "<span>" + bi(x) + "</span>").join("") +
  "</div>";
const dialog = (id, title, body) =>
  '<dialog id="' +
  id +
  '"><h2>' +
  bi(title) +
  square("close", id, "关闭|Close", "close") +
  "</h2>" +
  body +
  "</dialog>";
const mapButton = (cmd, val, label, img = "", cls = "") => button("map", cmd + ":" + val, label, img, cls);
const mapTabs = (cmd, items) =>
  '<div class="seg">' + items.map((a) => mapButton(cmd, ...a)).join("") + "</div>";
const planeNames = ["YZ", "XZ", "XY"];
const axisFields = (type) =>
  ["X", "Y", "Z"]
    .map(
      (axis, i) =>
        `<label>${axis}<input type="number" step="any" id="${type}${i}" aria-label="${type} ${axis}" data-field="${type}" data-i="${i}"></label>`,
    )
    .join("");
const tween = (id, label, min, max) =>
  `<label class="tween">${bi(label)}<input id="${id}" type="range" min="${min}" max="${max}" aria-label="${label.replace("|", " ")}"><output></output></label>`;
const cameraNames = { head: "头部|Head", left_wrist: "左腕|Left wrist", right_wrist: "右腕|Right wrist" };
const shapes = {
  box: "长方体|Box",
  sphere: "球体|Sphere",
  cylinder: "圆柱|Cylinder",
  mesh: "凸包|Convex hull",
};
const quality = {
  D: "可操作度|Manipulability",
  E: "限位余量|Joint margin",
  F: "碰撞间隙|Clearance",
  G: "关节位移|Joint travel",
  H: "无碰撞解数|Free IK count",
};
const units = ["m³", "°", "mm", "°", ""];
const qualityNote = {
  D: "最高雅可比可操作度|Maximum Jacobian volume",
  E: "最大的最小关节余量|Best minimum joint margin",
  F: "最大臂间隙，上限 30 mm|Best arm clearance · 30 mm cap",
  G: "最小关节总位移，不含绕行|Least endpoint travel · No detours",
  H: "采样去重后的无碰撞解数|Distinct collision-free solutions found",
};
const measureUI = `<details id="analysis"><summary>${bi("高级分析|Advanced metrics")}${icon("down")}</summary>
<div class="metricGrid">${Object.entries(quality)
  .map(([k, l]) => mapButton("layer", k, k + " · " + l))
  .join("")}</div>
<small>各指标独立取优 · Independent optima</small></details><div id="heat" hidden></div>`;
const facts = dialog(
  "quality",
  "无碰撞候选解|Collision-free candidates",
  `
<div class="buttons compareTools">${button("balance", "", "综合排序|Balanced order")}${button("anchor", "", "固定对照|Pin overlay")}</div>
<label class="tween" id="browse"><span id="iklabel"></span><input type="range" min="1" step="1" aria-label="浏览逆解 Browse solutions"><output></output></label>
<div id="ranking"></div><div id="choicesTable"></div><p>${bi("悬停预览，点击选中。蓝色预览，粉色固定。间隙上限 30 mm。|Hover to preview · Click to select · Pink is pinned · Clearance capped at 30 mm.")}</p>
<div class="buttons">${button("choose", "", "按选中关节解规划|Plan to this solution", "path", "primary")}</div>`,
);
const posInputs = (key, labels) =>
  '<div class="coord">' +
  labels
    .map((l, i) => "<label>" + l + '<input type="number" step="any" id="' + key + i + '"></label>')
    .join("") +
  "</div>";
const scenePanel = `<div id="worldPanel" hidden>
<section id="desk" hidden>
<h2>${bi("真机桌面|Robot table")}${square("lab", "world", "返回目标|Back to target", "close")}<div class="grow"></div>${button("table","toggle","关闭|Disable")}</h2>
<div class="buttons">${["高度|Height · cm","前沿距离|Edge · cm","偏航|Yaw · °"].map((label,i)=>`<label>${bi(label)}<input type="number" id="desk${i}" step="any"></label>`).join("")}</div>
<div class="buttons">${button("table","fit","从深度更新|Update from depth")}${button("table","apply","应用数值|Apply values","","primary")}</div>
<small id="deskNote"></small>
<small>${bi("目标夹指与桌面允许重叠 6 cm，其他部件按原桌高检查|Target jaw overlap up to 6 cm · Rigid parts at table height")}</small>
</section>
<section><h2>${bi("场景编辑|Scene editor")}<div class="grow"></div>${square("lab", "world", "返回目标|Back to target", "close")}</h2>
<div class="buttons">${["box", "cylinder", "sphere"].map((k) => button("create", k, shapes[k])).join("")}</div>
<div class="buttons importMesh">${button("upload", "", "导入 STL / OBJ|Import convex hull")}<select id="meshUnit" aria-label="模型单位 Model units"><option>mm</option><option>cm</option><option>m</option></select><input type="file" id="modelFile" hidden accept=".stl,.obj"></div>
<small>沿用本体、支架和桌面 · Robot, mounts and table included</small></section>
<section id="projectBar" class="buttons">${button("project", "save", "保存场景|Save scene")}${button("project", "load", "加载场景|Load scene")}<input id="projectFile" type="file" accept=".json" hidden></section>
<section><div id="items"></div><div id="editObject">
${section("中心 · 桌面参考系|Center · Table frame", "cm")}${posInputs("obj", ["X", "Y", "Z"])}
${section("尺寸|Dimensions", "cm")}${posInputs("size", ["X", "Y", "Z"])}
<div class="buttons yawField"><label>${bi("偏航|Yaw · °")}<input id="objYaw" type="number" step="any"></label>${button("floor", "", "贴桌面|On table")}</div>
<div class="buttons">${button("fixture", "apply", "应用|Apply", "", "primary")}${button("fixture", "delete", "删除|Delete")}</div>
</div><small id="objectHelp"></small></section>
</div>`;
function auxButton(i, value, label, glyph = "", description = label) {
  const text = description.replace("|", " · ");
  return '<button type="button" data-aux="' + i + '" data-value="' + value +
    '" title="' + text + '" aria-label="' + text + '">' + (glyph || bi(label)) + '</button>';
}
function auxRow(i, name, minus, plus) {
  const text = name.replace("|", " · ");
  return '<div class="quickRow"><label for="aux' + i + '">' + bi(name) + '</label>' +
    minus + '<input id="aux' + i + '" type="range" step="' + (i < 2 ? "0.1" : "1") +
    '" aria-label="' + text + '">' + plus + '<output id="actual' + i +
    '" title="' + (i < 2 ? "反馈角度 · Measured angle" : "指令开度 · Commanded opening") +
    '">—</output></div>';
}
function jawRow(i, label, zh, en) {
  return auxRow(i, label,
    auxButton(i, 0, "闭合|Close", "", "闭合" + zh + "|Close " + en),
    auxButton(i, 100, "打开|Open", "", "打开" + zh + "|Open " + en),
  );
}
function gripSettings(i, name) {
  const slider = (field, label) => `<label>${bi(label)}
    <input type="range" min="0" max="100" step="1" value="50" id="jaw${field}${i}"
      aria-label="${name.replace("|"," ")} ${label.replace("|"," ")}">
    <output for="jaw${field}${i}">50</output></label>`;
  return `<div class="gripGroup"><strong>${bi(name)}</strong>
    ${slider("Speed","速度|Speed")}${slider("Force","力度|Force")}</div>`;
}
const quickDock = `<div id="axisDock" hidden>
<div id="jawDock">
${jawRow(2,"左夹爪|Left gripper","左夹爪","left gripper")}
${jawRow(3,"右夹爪|Right gripper","右夹爪","right gripper")}
</div>
<details id="quickDock">
<summary>${bi("头部相机|Head camera")}<span class="grow"></span><span id="quickState"></span>${icon("down")}</summary>
<div id="quickTray">
<div class="quickHead">${bi("头部相机|Head camera")}<span class="grow"></span>
${auxButton("center",0,"回中|Center")}${auxButton("initial",0,"初始|Initial")}</div>
${auxRow(0,"俯仰|Pitch",auxButton(0,-5,"抬头 5°|Look up 5°","↑"),auxButton(0,5,"低头 5°|Look down 5°","↓"))}
${auxRow(1,"偏航|Yaw",auxButton(1,5,"左转 5°|Look left 5°","←"),auxButton(1,-5,"右转 5°|Look right 5°","→"))}
</div></details>
<details id="gripMenu"><summary title="速度与力度 · Speed & force">速度 / 力度 ${icon("down")}</summary>
<div id="gripTray">
${gripSettings(2,"左夹爪|Left gripper")}${gripSettings(3,"右夹爪|Right gripper")}
<div class="gripHint">${bi("下次调节开度时生效 · 力度为指令值|Applies on next opening change · Force is a setting")}</div>
</div></details></div>`;
const cameraPanel = `<div id="cameraPanel" hidden>
<section><h2>${bi("三路相机|RGB-D cameras")}<div class="grow"></div>${square("lab", "camera", "返回目标|Back to target", "close")}</h2>
<div id="captureStatus"></div><div class="buttons">${button("cam", "start", "加载记录|Load snapshot", "", "primary")}${button("cam", "freeze", "定格|Freeze")}${button("cam", "close", "清除|Clear")}</div></section>
<div id="feedSettings" hidden>
${button("pinFeeds", "", "常驻三路画面|Pin camera views", "camera")}
</div>
<section id="cameraTools">
<div id="cloudEyes" hidden><span>${bi("点云来源|Cloud sources")}</span></div>
<div class="buttons">${button("cam", "cloud", "点云|Cloud")}${button("cam", "frusta", "视锥|Frusta")}${button("cam", "axes", "坐标轴|Axes")}</div>
<div id="cloudQuality" hidden>${group("quality", [["clean","增强点云|Enhanced"],["raw","原始点云|Original"]])}</div>
<div id="cloudDensity"><span>${bi("点云密度|Cloud density")}</span>
${group("density", [["9","轻量|Lite"], ["5","标准|Standard"], ["3","精细|Fine"], ["2","高清|HD"], ["1","全量|Full"]])}</div>
<div id="selfFilter" hidden>${button("cam","selfPoints","显示自身点云|Show robot points")}</div><div id="cloudStat"></div><div id="capturePose" class="buttons">${button("cam", "inspect", "切换姿态|Switch pose")}<div id="captureNote"></div></div>
<div id="tiles">${Object.entries(cameraNames)
  .map(
    ([k, l]) =>
      '<div class="tile" id="tile' +
      k +
      '"><div class="line">' +
      button("expand", k, l) +
      button("eye", k, "显示|Show") +
      '</div><div class="photo"><img alt="' +
      l +
      '" data-eye="' +
      k +
      '"><i hidden></i></div></div>',
  )
  .join("")}</div>
<div id="depthPick"></div><div class="buttons">${button("cam", "use", "设为抓取点|Set grasp point", "", "primary")}</div>
<small>点云仅供观察，不参与碰撞检测。| Visual reference only · No depth collisions</small>
</section></div>`;

const mapPanel = `
<div id="survey" class="glass">
<div class="strip">${mapTabs("space", [
  ["point", "单点|Point"],
  ["xy", "平面|XY plane"],
  ["xyz", "空间|XYZ volume"],
])}
${mapButton("yaw", "", "偏航|Yaw", "", "yawToggle")}${square("toggle", "scanPanel", "扫描设置|Scan settings", "tune")}</div>
<div id="scanScope" hidden></div>
<button id="progress" data-key="toggle" data-val="scanPanel"></button>
<div id="yawReadout" hidden>
<div class="line"><strong id="yawPose"></strong><small>Yaw · Δ15°</small></div>
${mapTabs("yawMode", [["end", "终点|Endpoint"], ["direct", "直连|Direct"], ["path", "含绕行|All paths"]])}
<div class="yawRamp"><span>0</span><i></i><span>24</span>${mapButton("numbers", "", "数字|Counts")}</div>
<div id="yawDetail"></div>
</div>
<div id="diffBar" hidden></div><div id="scanPanel" hidden>
${section("扫描范围|Scan region")}
${mapTabs("region", [
  ["robot", "机身周围|Around robot"],
  ["table", "桌面|Table area"],
  ["park", "下垂附近|Near Park"],
])}
<div class="line"><h3>${bi("采样间隔|Spacing")} · cm</h3>${mapButton("lock", "", "联动步长|Link axes", "lock", "square")}</div>
<div class="fields" id="steps">${axisFields("step")}</div>
<div id="sliceOptions">
${section("跟随抓取点切片|Follow grasp point")}
${mapTabs("slice", [
  [2, "水平|XY"],
  [1, "纵向|XZ"],
  [0, "横向|YZ"],
])}
<small id="samplePlane"></small></div>
<div id="fixedTest">${section("判定条件|Reachability test")}
${mapTabs("layer", [
  ["A", "关节限位|Joint limits"],
  ["B", "终点无碰撞|Clear endpoint"],
  ["C", "找到路径|Path found"],
])}
${measureUI}<div id="mapNote"></div><div id="detour">${mapButton("detour", "", "查看绕行点|Show detour")}</div></div>
<div class="line controls">${mapButton("control", "pause", "暂停|Pause")}${mapButton("control", "resume", "继续|Resume")}${mapButton("control", "cancel", "取消|Cancel")}</div>
<details><summary>${bi("显示选项|Display")}${icon("down")}</summary>
${tween("opacity", "不透明度|Opacity", 5, 100)}${tween("radius", "点半径|Point radius", 1, 35)}
<div class="pair">${mapButton("envelope", "", "半透明包络|Envelope")}${mapButton("miss", "", "显示未通过点|Show misses")}</div>
<small id="drawLimit"></small></details>
<details><summary>${bi("自定义范围|Custom bounds · cm")}${icon("down")}</summary>
<div class="line">${bi("下界|Minimum")}${mapButton("box", "", "拖动边界|Drag bounds")}</div>
<div class="fields">${axisFields("low")}</div>
<div class="line">${bi("上界|Maximum")}${mapButton("region", "robot", "恢复默认|Reset")}</div>
<div class="fields">${axisFields("high")}</div>
</details>
<details id="report"><summary>${bi("对比和导出|Compare & export")}${icon("down")}</summary>
<div class="pair">${mapButton("compare", "", "对比实验|Compare trials")}${mapButton("paths", "", "全图规划|Plan all points")}</div>
<div id="refEditor" hidden>
<div id="conditions"></div>
<div class="pair">${button("ref", "capture", "固定当前组|Pin current setup")}${button("ref", "reset", "只对比限位|Limits only")}</div>
<div class="pair"><select id="rSide" aria-label="对照臂 Reference arm"><option value="left">左臂 · Left</option><option value="right">右臂 · Right</option></select>
<select id="rProfile" aria-label="对照限位 Reference limits"><option value="keep">保留 · Keep</option><option value="current">新版 · 2.8.7</option><option value="legacy">旧版 · ±43°</option></select></div>
<div class="fields">${["俯仰|Pitch °", "偏航|Yaw °", "横滚|Roll °", "偏移|Offset mm"].map((label, i) => "<label>" + bi(label) + '<input id="ref' + i + '" type="number" step="any"></label>').join("")}</div>
${button("ref", "apply", "应用对照参数|Apply reference", "", "primary")}
</div><div id="stats"></div><div class="pair">${mapButton("export", "json", "导出数据|JSON")}${mapButton("export", "md", "导出统计|Markdown")}</div>
</details>
</div></div>
`;
const quantities = [
  "角度|Angle · °",
  "速度|Velocity · °/s",
  "加速度|Acceleration · °/s²",
  "加加速度|Jerk · °/s³",
];
const trajectoryPanels = `<div id="timing" class="glass" hidden>
<div class="line"><strong>${bi("轨迹速度|Trajectory speed")}</strong><output id="eta"></output>${square("toggle", "curves", "关节曲线|Joint curves", "chart")}${square("toggle", "timing", "关闭|Close", "close")}</div>
<div class="buttons">${[10, 25, 50, 75, 100].map((n) => button("scale", String(n), n + "%")).join("")}</div>
<div class="line" id="review"></div>
<div id="peakTitle" class="line"></div><div id="extrema"></div>
<div class="buttons">${button("trajectory", "preview", "按轨迹速度预览|Preview at 1×", "", "primary")}${button("trajectory", "export", "导出轨迹|Export JSON")}</div>
<button id="simHold" type="button" hidden>${bi("长按 1.5 秒模拟执行|Hold 1.5 s to simulate")}</button>
<div id="simHint" hidden></div>
<div class="line" id="simOnly">${bi("仅仿真 · 动态上限未实机验证|Simulation only · Limits unverified")}<button disabled>${bi("真机执行|Run on robot")}</button></div>
${button("simulate", "log", "上次模拟记录|Last simulation log", "", "lastLog")}
</div>
<div id="curves" class="glass" hidden><div class="line"><select id="derivative" aria-label="曲线类型 Curve type">${quantities.map((name, i) => '<option value="' + i + '">' + name.replace("|", " · ") + "</option>").join("")}</select>${square("toggle", "curves", "关闭|Close", "close")}</div>
<svg id="graph" viewBox="0 0 500 150" preserveAspectRatio="none"></svg><div id="curveLegend"></div></div>`;
const types = {
  free: "自由避障|Free",
  joint: "关节直连|Joint",
  linear: "直线|Linear",
  gripper: "夹爪|Gripper",
  head: "头部|Head",
  wait: "等待|Wait",
};
const notes = {
  free: "从上一段终点规划到黄色夹爪，可绕行|Plan from the previous end to the target, with detours",
  linear: "沿直线到目标抓取点，姿态同步插值|Straight grasp path with orientation interpolation",
  joint: "使用所选关节角|Use selected joint angles",
  head: "记录头部俯仰和偏航|Capture head pitch and yaw",
  gripper: "当前侧夹爪开度|Selected gripper opening · %",
  wait: "停留时间|Pause duration · s",
};
const gates = {
  limits: "当前反馈超出限位，已禁止执行|Feedback outside active limits · Commands blocked",
  idle: "尚未连接|Disconnected",
  connecting: "等待控制器反馈|Waiting for feedback",
  readonly: "只读连接，无法发送指令|Read-only session · Commands disabled",
  sending: "正在等待到达反馈|Waiting for measured arrival",
  unstable: "反馈滞后或尚未静止|Delayed feedback or motion detected",
  changed: "起点改变，等待重新规划|Start changed · Replanning required",
  lost: "连接中断，请检查设备与页面数量|Connection lost · Check controller and open tabs",
  uncertain: "运动结果未知，请现场核对|Motion unconfirmed · Check the robot locally",
  version: "设备或版本未核实，仅读取|Unverified device or version · Read only",
};
const cmd = (k, t) => button("prog", k, t);
const programPanel = `<div id="program" hidden>
<section><h2>${bi("任务序列|Task sequence")}<span class="grow"></span>${cmd("save", "导出|Export")}${cmd("load", "导入|Import")}<input hidden id="recipe" type="file" accept=".json">${square("drawer", "", "返回编辑|Back to editing", "close")}</h2>
<div class="kinds">${Object.entries(types)
  .map(([k, l]) => button("kindStep", k, l))
  .join("")}</div>
<div id="spec"><div id="hint"></div><input id="param" type="number" min="0" max="100" value="50"></div>
<div class="buttons">${button("prog", "add", "添加到末尾|Append", "", "primary")}${cmd("insert", "插入前方|Insert before")}${cmd("replace", "替换|Replace")}</div>
</section>
<div id="playlist" class="scroll"></div>
<footer><div id="seqMsg"></div>
<div class="buttons" id="seqTools">${cmd("edit", "编辑|Edit")}${cmd("up", "上移|Up")}${cmd("down", "下移|Down")}${cmd("copy", "复制|Copy")}${cmd("delete", "删除|Delete")}</div>
<div class="buttons" id="seqSeek"><input id="scrub" type="range" min="0" max="1" step=".001" aria-label="任务时间 Task time"><output id="seqTime"></output></div>
<div class="buttons">${button("prog", "plan", "重新规划|Replan", "path", "primary")}${cmd("play", "播放任务|Play all")}${cmd("stop", "退出预览|Exit preview")}</div>
</footer></div>`;
const linkDialog = dialog(
  "connect",
  "状态同步|State sync",
  `
<div id="device"></div><div class="buttons">${button("link", "connect", "连接|Connect")}${button("link", "disconnect", "断开|Disconnect")}</div>
<div id="feedback"></div>
<div id="gate"></div>
<div id="diagnostics" hidden>
<div class="line"><b>${bi("只读诊断|Read-only diagnostics")}</b><span id="readWindow"></span></div>
<div id="readStats"></div>
<div class="line" id="preflight"></div>
<details><summary>${bi("检查详情|Check details")}${icon("down")}</summary><div id="readChecks"></div></details>
<div class="buttons">${button("diagnostics", "start", "记录 30 秒|Record 30 s", "", "primary")}${button("diagnostics", "cancel", "停止记录|End recording")}${button("diagnostics", "review", "重新检查|Recheck")}${button("diagnostics", "export", "导出报告|Export JSON")}</div>
<div class="buttons">${button("diagnostics", "prefix", "导出单臂轨迹 · 不运动|Export arm path · No motion")}</div>
<div id="readProgress"><div></div></div><div id="readResult"></div>
</div>
<div id="hardwareNote"></div>`,
);

host.innerHTML = `
<header><strong><i>${icon("robot")}</i>Tron2 <span>GUI</span></strong>
<nav>${button("page", "workspace", "工作空间|Workspace", "cube")}${button("drawer", "", "任务|Tasks", "path")}${button("lab", "world", "场景|Scene", "cube")}${button("lab", "camera", "相机|RGB-D", "camera")}</nav>
<div class="grow"></div><div id="sourceBox" hidden>
<button id="connection" data-key="pop" data-val="sourceMenu"></button>
<div id="sourceMenu" class="glass popup" hidden>
${button("switch","sim","连接仿真|Connect Isaac Lab","cube")}
${button("switch","robot","连接真机|Connect robot","robot")}
${button("switch","none","断开连接|Disconnect")}
<div id="sourceDetail"></div>
${button("switch","startSim","后台启动仿真|Start Isaac in background")}
${button("switch","stopSim","关闭仿真进程|Shut down Isaac")}
</div></div><button id="offline" data-key="open" data-val="connect"></button>
${button("open", "limits", "当前限位|Current · 2.8.7", "tune", "profile")}
${square("theme", "", "切换主题|Switch theme", "sun")}${square("open", "help", "操作帮助|Controls", "help")}${square("collapse", "", "侧栏|Side panel", "side")}</header>
<main>
<div id="surfacePad" hidden></div>
${mapPanel}
<div class="toolbar glass">
<div id="modes">${[
  ["all", "组合|Combined · T", "all"],
  ["move", "平移|Translate · G", "move"],
  ["rotate", "旋转|Rotate · R", "rotate"],
  ["hide", "隐藏操纵器|Hide gizmo", "hide"],
]
  .map((x) => square("mode", ...x))
  .join("")}</div>
${button("pop", "views", "视角|Views", "cube")}${button("pop", "layers", "图层|Layers", "layers")}${square("view", "focus", "聚焦目标|Focus · F", "focus")}${square("view", "home", "复位视角|Home view", "home")}</div>
<div id="closeViews" class="glass" hidden>
${button("surface", "", "选抓取点|Pick grasp", "focus")}
${[["closeGoal","靠近目标|Target"],["closeHand","靠近手|Hand"],["graspTop","俯视|Top"],["graspSide","侧视|Side"],["toolView","指尖斜视|Tips"],["home","全局|Home"]].map(x=>button("view",...x)).join("")}
</div>
<div id="views" class="popup glass" hidden>${[
  ["home", "斜视|Perspective"],
  ["top", "俯视|Top"],
  ["front", "正面|Front"],
  ["side", "侧视|Side"],
]
  .map((x) => button("view", ...x))
  .join("")}</div>
<div id="layers" class="popup glass" hidden>${Object.keys(layers)
  .map((k) => button("layer", k, layers[k]))
  .join("")}</div>
<div id="summary" class="glass"><button id="indicator" data-key="summary"><i></i><span id="status"></span>${icon("down")}</button>
<div id="info"><small id="jawNote">${bi("夹指桌面容差 6 cm|Jaw overlap up to 6 cm")}</small><div id="contact"></div><div id="count"></div><div id="solutions">
${square("cycle", "-1", "上一个解|Previous solution", "back")}<output id="index"></output>${square("cycle", "1", "下一个解|Next solution", "next")}
</div><div id="angles"></div><div id="near"></div><div id="scoreEntry">${button("scores", "", "比较候选解|Compare solutions", "chart")}</div>${legends}</div></div>
${trajectoryPanels}
<div class="glass" id="runBar" hidden>
<div id="runLine"><div id="runName"></div><div id="runTime"><output id="runClock"></output><div id="runTrack"><div></div></div></div>
<div id="runPeak"></div>
${button("simulate", "stop", "停止模拟|Stop · Esc", "", "stopSim")}
${button("simulate", "replan", "从停点重规划|Replan from here", "", "primary")}
${button("simulate", "log", "记录|Log")}
${square("simulate", "dismiss", "关闭|Close", "close")}
</div></div>
<div id="toast" class="glass" hidden></div>
</main>
<div id="feedRail" hidden></div>
<aside>
<div id="monitor" class="scroll" hidden>
<section><h2>${bi("模拟执行|Simulated execution")}<span class="grow"></span><b id="simRate"></b></h2>
<div class="line" id="simStats"><div>${bi("当前最大误差|Current max error")}<b id="simError"></b></div><div>${bi("仿真步数|Simulation ticks")}<b id="simTick"></b></div></div>
<div class="simKeys"><span>${bi("规划路径|Planned path")}</span><span>${bi("反馈轨迹|Simulated trace")}</span></div>
</section>
<section id="simTable"><div class="simRow">${["关节|Joint", "指令|Target", "反馈|Feedback", "误差|Error"].map(bi).join("")}</div><div id="simJoints"></div></section>
<details open><summary>${bi("故障测试|Fault injection")}${icon("down")}</summary>
<div class="buttons">${button("simulate", "stall", "关节卡滞|Stall joints")}${button("simulate", "drop", "反馈中断|Drop feedback")}</div>
<div id="simFault"></div>
</details></div>
<div class="scroll" id="editorScroll">
<div id="deviceTools" hidden>
${quickDock}
<details id="presetMenu"><summary>双臂预设 ${icon("down")}</summary>
<div class="buttons" id="simPresets">
${button("isaac", "prepare", "双臂待命|Prepare")}
${button("isaac", "park", "双臂下垂|Park")}
</div>
</details></div>
<section id="start">${button("pop", "sources", "准备姿态|Ready pose", "robot", "source")}${sideButtons}<div id="dual">${button("dual", "", "双臂|Dual")}</div>
<div id="sources" class="popup glass" hidden>${["ready", "zero", "park", "snapshot", "detour"].map((k) => button("reset", k, sources[k])).join("")}<small id="stamp"></small></div></section>
<div id="workspace"><div id="pairInfo" hidden></div>
<div id="targetSwitch" hidden>${group("targetMode", [["pose","目标位姿|GUI IK"],["movep","点到点|LimX MoveP"],["movel","直线|LimX MoveL"],["joints","目标关节|Joint angles"]])}</div>
<section id="armEditor" hidden>
<div class="jointHeading"><strong id="jointArm"></strong><span id="jointBasis"></span></div>
${joints.slice(0, 7).map((label, i) => row("goalJoint", i, label, "J" + (i + 1), "°")).join("")}
<div class="buttons">${button("jointBase","start","使用起点角度|Use start angles")}${button("jointBase","ik","重新求逆解|Solve IK")}</div>
<div id="jointReadout"></div>
</section>
<div id="poseEditor">
<section><h2><i class="gold"></i>${bi("目标夹爪|Target gripper")}<div class="grow"></div>${button("align", "park", "定位下垂点|Show Park target", "focus")}${square("reset", "goal", "重置目标|Reset target", "rotate")}</h2>
${group("pivot", [
  ["grasp", "抓取点|Grasp point"],
  ["tcp", "工具中心|SDK TCP"],
])}
${row("offset", 0, "偏移量|Offset", "↗", "mm")}</section>
<section><div class="frame">${bi("参考系|Frame")}${group("frame", [
  ["table", "桌面|Table"],
  ["base", "基座|Base"],
  ["tool", "工具|Tool"],
])}</div>
<small id="frameNote"></small>
${section("位置|Position", "cm")}${names
  .slice(0, 3)
  .map((n, i) => row("pose", i, n, axes[i], ""))
  .join("")}
${section("姿态|Orientation", "°")}${names
  .slice(3)
  .map((n, i) => row("pose", i + 3, n, axes[i + 3], ""))
  .join("")}
</section>
</div>
<section id="workspaceOpening">${row("opening", 0, "开度|Opening", "◫", "%")}</section>
</div>
</div>
<footer><div id="actions"><button data-key="align" data-val="wristExit" hidden>${bi("预览分离|Preview separation")}</button>${button("plan", "", "规划路径|Plan path", "path", "primary")}</div>
<div id="armControl" hidden>
<div id="presetScene" hidden>${bi("快捷姿势 · 无桌测试|Presets · No table")}</div><div id="quickRow">
${button("quickPose", "prepare", "待命|Prepare")}
${button("quickPose", "home", "官方回位|Home")}
${button("quickPose", "park", "停车位|Park")}
</div>
<div id="armStatus" role="status"></div>
${button("armPath", "cancel", "取消规划|Cancel planning")}
${button("armPath", "send", "发送到真机|Send to Robot", "robot", "primary")}
${button("armPath", "stop", "停止发帧|Stop streaming")}
</div>
<div id="estimate"></div><section id="isaacPanel" hidden>
<div class="buttons" id="executeRow">${button("isaac", "sync", "同步起点|Sync start")}<button id="pathTime" type="button" data-key="toggle" data-val="timing" hidden></button>${button("isaac", "run", "执行路径|Run path", "", "primary")}</div>
<small id="isaacNote"></small>
<details id="moveError" hidden><summary role="alert"></summary><div></div></details></section>
</footer>
${programPanel}${scenePanel}${cameraPanel}</aside>${linkDialog}${facts}
${dialog("armConfirm", "发送到真机|Send to Robot", '<div id="armDetails"></div><div class="buttons">' + button("close", "armConfirm", "取消|Cancel") + button("armPath", "confirm", "确认执行|Confirm execution", "", "primary") + "</div>")}
${dialog("editStep", "编辑步骤|Edit step", '<div id="numericFields"></div><div class="buttons">' + button("prog", "confirm", "应用并标记待规划|Apply and mark pending", "", "primary") + "</div>")}
${dialog(
  "limits",
  "关节限位|Joint limits",
  group("profile", Object.entries(profiles)) +
    `
<p id="rule"></p><div id="customBox"><label><input type="checkbox" id="couple"> 腕部耦合 · Wrist coupling</label> <input id="cap" type="number" step="any"> °</div>
<div id="limitRows"></div><div id="saveBar">${button("save", "", "应用自定义限位|Apply custom limits", "", "primary")}</div><div id="error"></div>`,
)}
${dialog(
  "help",
  "操作帮助|Tron2 GUI controls",
  [
    ["图层 · Map", "拖动扫描状态行可移动面板|Drag the scan status row to move the panel."],
    [
      "扫描 · Scan",
      "选择平面或空间后自动扫描，点彩色样本设定抓取点|Scan automatically in XY or XYZ. Pick a sample to set the grasp point.",
    ],
    ["切片 · Slices", "显示离抓取点最近的采样层，可多选|Select one or more nearest grid planes."],
    ["规划 · Plan", "停手后自动规划单点，手动播放|Auto-plan after edits. Press Play to preview."],
    ["W A S D", "视角移动|Move camera"],
    ["Q / E", "降低 / 升高|Lower / Raise"],
    ["← ↑ ↓ →", "转动视角|Rotate view"],
    ["相机 · RGB", "单击选取表面，拖动保持桌面高度，点击缩略图切换|Click surface · Drag at fixed Z · Click thumbnail to switch"],
    ["滚轮 · Scroll", "相机主画面升降 5 mm，按 Shift 微调 1 mm|Camera Z ±5 mm · Shift ±1 mm"],
    ["[ / ]", "沿工具轴后退或前进 5 mm|Step along tool axis by 5 mm"],
    ["⌘ Z / ⇧⌘ Z", "撤销或重做目标编辑，已执行的动作不变|Undo or redo target edits only"],
    ["鼠标 · Mouse", "左键旋转，右键平移，滚轮缩放|Orbit, right-drag to pan, scroll to zoom"],
    ["G / R / T", "平移 / 旋转 / 组合|Translate / Rotate / Combined"],
    ["选抓取点 · Pick grasp", "点击点云或相机画面，定位可见表面，保留朝向。Esc 取消|Pick a cloud or camera surface. Orientation stays fixed. Esc to cancel."],
    ["选择手臂 · Arm", "在工作空间选择左臂或右臂|Select the left or right arm in Workspace."],
    ["F / Esc", "聚焦目标 / 取消|Focus target / Cancel"],
    ["Shift", "滚轮或加减键微调|Fine step with wheel or ±"],
    ["选点 · Pick", "Shift + 单击桌面设置 X、Y，保持高度|Shift-click table to set X and Y at current height"],
    ["目标关节 · Joint angles", "按选中逆解编辑 J1–J7，无解时从起点开始。真机编辑后点击执行关节，直接发送 MoveJ。|Edit J1–J7 from the selected IK or start. Run joints sends a direct MoveJ on hardware."],
    ["快照 · Snapshot", "在起点菜单载入已保存的真机姿态|Load recorded feedback from the start menu"],
  ]
    .map(([key, label]) => "<p><kbd>" + key + "</kbd>" + bi(label) + "</p>")
    .join(""),
)}
`;
let state, editing, toastTimer, limitDraft;
let kind = "free",
  pick = -1,
  dragIndex = -1,
  tableKey = "";
const taskButton = (k) => host.querySelector('[data-key="prog"][data-val="' + k + '"]');
const connButton = (k) => host.querySelector('[data-key="link"][data-val="' + k + '"]');
const stepCmd = (...args) => send("program", args);
function describe(step) {
  const vals = step.values;
  const side = step.side === "left" ? "左 L" : "右 R";
  if (step.kind === "wait") return vals[0] + " s";
  if (step.kind === "head") return vals.map((v) => fmt((v * 180) / Math.PI, 1) + "°").join(" / ");
  if (step.kind === "gripper") return side + " · " + vals[0] + "%";
  if (step.kind === "joint") return side + " · J1–7 · °";
  return (
    side +
    " · " +
    vals
      .slice(0, 3)
      .map((x) => fmt(x, 1))
      .join(", ") +
    " cm"
  );
}
function drawProgram(p) {
  const n = p.steps.length;
  const drawer = host.querySelector("[data-key=drawer]");
  drawer.classList.toggle("active", !get("program").hidden);
  const sequence = !!state?.io?.task;
  drawer.querySelector(".bi").innerHTML = (sequence ? "序列" : "任务") + (n ? " · " + n : "") +
    (sequence ? "<small>Sequence</small>" : "<small>Tasks</small>");
  if (get("program").hidden) return;
  pick = Math.min(n - 1, Math.max(pick, 0));
  all("[data-key=kindStep]").forEach((el) => el.classList.toggle("active", el.dataset.val === kind));
  setBi(get("hint"), notes[kind]);
  show("param", ["wait", "gripper"].includes(kind));
  const key = JSON.stringify([p.steps, p.clips, p.error, pick]);
  if (key !== tableKey) {
    tableKey = key;
    get("playlist").innerHTML =
      p.steps
        .map((step, i) => {
          const c = p.clips[i],
            badge = c
              ? { C1: "直连 · Direct", C2: "绕行 · Detour" }[c[0]] || "已检查 · Checked"
              : p.error && i === p.clips.length
                ? "未通过 · Failed"
                : "待规划 · Pending";
          const details =
            step.kind === "joint"
              ? step.values.map((x) => fmt((x * 180) / Math.PI, 1)).join("  ")
              : step.values.length === 6
                ? "P / Y / R　" +
                  step.values
                    .slice(3)
                    .map((x) => fmt(x, 1) + "°")
                    .join("　") +
                  " · " +
                  step.offset +
                  " mm"
                : "";
          return (
            '<button draggable="true" data-key="step" data-val="' +
            i +
            '" class="clip ' +
            (pick === i ? "selected" : "") +
            '"><b>' +
            String(i + 1).padStart(2, "0") +
            "</b><span>" +
            bi(types[step.kind]) +
            "</span><span>" +
            describe(step) +
            '<small class="' +
            (c ? "pass" : "") +
            '">' +
            badge +
            (c ? " · " + fmt(c[1], 2) + " s" : "") +
            "</small></span>" +
            (pick === i && details ? '<small class="params">' + details + "</small>" : "") +
            "</button>"
          );
        })
        .join("") ||
      '<div class="empty">' +
        bi("从当前姿态添加第一步|Add a first step from the current pose") +
        "</div>" +
        button("prog", "demo", "试试 7 步抓取示例|Try a 7-step demo", "path", "primary") +
        "<small>重置左臂、起点和限位 · Reset to current limits and Ready pose</small>";
  }
  if (taskButton("demo")) taskButton("demo").disabled = state.link.connected || state.page === "teach";
  all(".clip").forEach((el, i) => el.classList.toggle("current", i === p.current));
  for (const k of ["insert", "replace", "up", "down", "copy", "delete"])
    taskButton(k).disabled = !n || (k === "up" && !pick) || (k === "down" && pick === n - 1);
  if (p.playing && p.current >= 0) {
    const clip = all(".clip")[p.current];
    if (clip) clip.scrollIntoView({ block: "nearest" });
  }
  taskButton("play").disabled = !n || p.pending || p.clips.length !== n;
  setBi(taskButton("play"), p.playing ? "暂停任务|Pause all" : "播放任务|Play all");
  taskButton("plan").disabled = !n || p.pending;
  taskButton("stop").disabled = p.current < 0 && !p.pending;
  taskButton("save").disabled = !n;
  show("seqTools", n);
  show("seqSeek", !!p.length);
  get("scrub").value = p.time / (p.length || 1);
  get("scrub").style.setProperty("--fill", get("scrub").value * 100 + "%");
  get("seqTime").textContent = fmt(p.time, 1) + " / " + fmt(p.length, 1) + " s";
  const err =
    { linear: "无法保持直线|Straight path failed", limits: "超出限位|Outside limits", ...statusLabels }[
      p.error
    ] || statusLabels.failed;
  setBi(
    get("seqMsg"),
    p.error
      ? "#" + (p.clips.length + 1) + " · " + err
      : p.pending
        ? "逐段检查中|Checking sequence"
        : p.clips.length + " / " + n + " 已检查 · 仅仿真|Checked · Simulation only",
  );
}
function drawer(open) {
  if (open) document.body.classList.remove("folded");
  get("program").hidden = !open;
  drawTiming(state);
  host.querySelector("aside").classList.toggle("tasks", open);
  stepCmd(open ? "open" : "close");
  if (open) {
    kind = state.page === "teach" ? "joint" : "free";
    tableKey = "";
  }
  drawProgram(state.program);
  videoEditor.sync();
}
let editStep;
function editProgram(op) {
  if (op === "edit") {
    const step = state.program.steps[pick];
    if (!step) return;
    const angles = ["head", "joint"].includes(step.kind);
    const labels =
      step.kind === "joint"
        ? joints.slice(0, 7)
        : step.kind === "head"
          ? joints.slice(7)
          : step.kind === "wait"
            ? ["时长|Duration"]
            : step.kind === "gripper"
              ? ["开度|Opening"]
              : [...names, "偏移量|Offset"];
    const input = labels
      .map((label, i) => {
        const v = i === 6 && !angles ? step.offset : step.values[i];
        const unit = angles
          ? "°"
          : step.kind === "wait"
            ? "s"
            : step.kind === "gripper"
              ? "%"
              : i === 6
                ? "mm"
                : i < 3
                  ? "cm"
                  : "°";
        return (
          "<label>" +
          bi(label) +
          '<input type="number" step="any" value="' +
          fmt(angles ? (v * 180) / Math.PI : v, 6) +
          '"><b>' +
          unit +
          "</b></label>"
        );
      })
      .join("");
    get("numericFields").innerHTML =
      "<p>" +
      bi(types[step.kind]) +
      "　" +
      (step.values.length === 6 ? "桌面参考系 · Table frame" : "") +
      "</p>" +
      input;
    editStep = { pick, step, angles, rev: state.program.revision };
    get("editStep").showModal();
    return;
  }
  if (op === "confirm") {
    const { pick: i, step, angles, rev } = editStep;
    const values = all("#numericFields input").map((x, j) =>
      x.value === x.defaultValue
        ? (step.values[j] ?? step.offset)
        : x.valueAsNumber * (angles ? Math.PI / 180 : 1),
    );
    const offset = step.values.length === 6 ? values.pop() : step.offset;
    if (!values.every(Number.isFinite) || !Number.isFinite(offset)) return;
    stepCmd("edit", rev, i, values, offset);
    get("editStep").close();
    return;
  }

  const n = state.program.steps.length;
  if (op === "demo") {
    pick = 0;
    stepCmd("demo");
    return;
  }
  if (op === "load") {
    get("recipe").click();
    return;
  }
  if (op === "save") {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify({ version: 1, steps: state.program.steps }, null, 2)], {
        type: "application/json",
      }),
    );
    a.download = "TRON2-task.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    return;
  }
  if (["add", "insert", "replace"].includes(op)) {
    pick = op === "add" ? n : pick;
    stepCmd(op === "replace" ? "replace" : "insert", pick, kind, get("param").valueAsNumber);
  } else if (op === "up" || op === "down") {
    const old = pick;
    pick += op === "up" ? -1 : 1;
    stepCmd("move", old, pick);
  } else if (["copy", "delete"].includes(op)) {
    stepCmd(op, pick);
    if (op === "copy") pick++;
  } else stepCmd(op);
}
get("recipe").onchange = async (e) => {
  try {
    const file = e.target.files[0];
    if (!file || file.size > 40000) throw Error();
    const data = JSON.parse(await file.text());
    if (data.version !== 1 || !Array.isArray(data.steps)) throw Error();
    if (!state.program.steps.length || confirm("替换当前序列？ Replace this task?"))
      stepCmd("import", data.steps);
  } catch {
    toast("任务文件无效|Invalid task file");
  }
  e.target.value = "";
};
get("playlist").ondragstart = (e) => {
  dragIndex = +e.target.closest(".clip").dataset.val;
  e.dataTransfer.setData("text/plain", String(dragIndex));
};
get("playlist").ondragover = (e) => e.preventDefault();
get("playlist").ondrop = (e) => {
  e.preventDefault();
  const el = e.target.closest(".clip");
  if (el && dragIndex >= 0) {
    pick = +el.dataset.val;
    stepCmd("move", dragIndex, pick);
  }
  dragIndex = -1;
};
get("scrub").oninput = (e) => stepCmd("seek", +e.target.value);
const checkNames = {
  disconnected: "尚未连接|Disconnected",
  version: "设备或主控版本未确认|Unverified identity or firmware",
  stale: "反馈已过期|Stale feedback",
  moving: "等待稳定反馈|Waiting for stable feedback",
  limits: "当前姿态超限|Outside current bounds",
  workspace: "请返回工作空间|Return to workspace",
  mismatch: "起点或夹爪已变化|Start pose or grippers changed",
  checking: "正在复核|Reviewing",
  calibration: "未载入匹配标定|Calibration missing",
  collision: "模型检测到碰撞或超限|Collision or joint limit",
  endpoint: "终点偏差超限|Goal outside tolerance",
  no_path: "起点已检查，暂无路径|Start checked · No path",
  unsupported: "此轨迹暂不支持复核|Unsupported path",
  checked: "模型路径复核通过|Model path checked",
  failed: "复核失败|Review failed",
};
function drawDiagnostics(s) {
  const d = s.diagnostics;
  show("diagnostics", !!d && (s.link.connected || !!d.result));
  if (!d || get("diagnostics").hidden) return;
  const m = d.live,
    c = d.preflight,
    seen = s.link.connected && s.link.q.length > 0;
  const buttonFor = (key) => host.querySelector('[data-key="diagnostics"][data-val="' + key + '"]');
  buttonFor("start").hidden = d.recording;
  buttonFor("start").disabled = !seen;
  buttonFor("cancel").hidden = !d.recording;
  buttonFor("export").hidden = !d.result;
  buttonFor("review").disabled = !seen;
  buttonFor("prefix").hidden = c.status !== "checked" || !!s.robotPath;
  const num = (n, unit = "") => (Number.isFinite(n) ? n.toFixed(2) + unit : "—");
  setBi(
    get("readWindow"),
    s.link.connected ? "最近 " + (m.pairs || 0) + " 组|Rolling window" : "上次连接|Last session",
  );
  get("readStats").innerHTML = [
    ["新反馈|Fresh pairs", num(m.new_pair_hz, " Hz")],
    ["整组往返 P95|Pair RTT · P95", num(m.pair_rtt_ms?.p95, " ms")],
    ["起点最大偏差|Start deviation", num(c.start_delta_deg, "°")],
  ]
    .map(([name, val]) => "<div>" + bi(name) + "<b>" + val + "</b></div>")
    .join("");
  const ready = c.status === "checked";
  get("preflight").classList.toggle("passed", ready);
  get("preflight").innerHTML =
    bi(checkNames[c.status]) + bi(s.robotPath ? "单臂控制|Arm control" : "执行关闭|Motion disabled");
  const yes = (x) => (x === undefined ? "—" : x ? "通过|Pass" : "未通过|Fail");
  get("readChecks").innerHTML = [
    ["设备与版本|Identity & firmware", yes(c.identified === undefined ? undefined : c.verified)],
    ["静止且反馈有效|Stable & fresh", yes(c.stable)],
    ["标定已加载|Calibration loaded", yes(c.calibration_loaded)],
    ["规划起点|Planning start", c.start_usable && !c.within_limits ? "已贴回限位|Clipped to limits" : yes(c.within_limits)],
    ["起点与双夹爪匹配|Start & grippers match", yes(c.aligned)],
    ["关节往返 P95|Joint RTT · P95", num(m.joint_rtt_ms?.p95, " ms")],
    ["夹爪往返 P95|Gripper RTT · P95", num(m.gripper_rtt_ms?.p95, " ms")],
    ["时间戳差 P95|Timestamp skew · P95", num(m.pair_skew_ms?.p95, " ms")],
    ["现场、控制模式及动态上限|Scene, mode & dynamic limits", "未验证|Unverified"],
  ]
    .map(([name, val]) => '<div class="line">' + bi(name) + bi(val) + "</div>")
    .join("");
  show("readProgress", d.recording);
  get("readProgress").firstChild.style.width = 100 * d.progress + "%";
  const result =
    d.result === "complete"
      ? "已记录|Recorded"
      : d.result === "interrupted"
        ? "连接中断|Interrupted"
        : "已取消|Cancelled";
  if (d.recording)
    setBi(
      get("readResult"),
      "记录中 " + Math.floor(d.progress * 30) + " / 30 s|Recording · Existing poll rate",
    );
  else if (d.result)
    get("readResult").innerHTML =
      bi(result) +
      "<span>" +
      (d.stats.pairs || 0) +
      " · " +
      num(d.stats.new_pair_hz, " Hz") +
      " · P95 " +
      num(d.stats.pair_rtt_ms?.p95, " ms") +
      "</span>";
  else setBi(get("readResult"), "沿用当前读取频率，报告保存在本机|Uses existing polling · Saved locally");
}
function presetMessage(a) {
  if (a.preset) {
    if (a.planning) return "正在规划双臂路径|Planning both arms";
    return a.preset === "prepare" ? "双臂正在前伸待命|Moving to Prepare" : "双臂正在下垂|Moving to Park";
  }
  return {
    already: "已在该姿态|Already at preset",
    limits: "当前姿态或预设超出限位|Start or preset outside limits",
    blocked: "未找到无碰撞路径|No collision-free path found",
    stale: "反馈中断，请重试|Feedback interrupted · Retry",
    failed: "预设规划失败|Preset planning failed",
  }[a.presetIssue];
}
const dojoNames = {
  stack_blocks: "叠积木|Stack blocks",
  stack_bowls: "叠碗|Stack bowls",
  hang_mugs: "挂杯子|Hang mugs",
  push_T: "推 T 形块|Push T",
  pack_objects_into_box: "物品装箱|Pack objects into box",
  insert_tubes: "插试管|Insert tubes",
};
function mountDojo() {
  const drawer = raw("drawer", "");
  drawer.title = "任务序列 · Task sequence";
  drawer.setAttribute("aria-label", drawer.title);
  get("offline").insertAdjacentHTML("beforebegin", `
    <div id="dojo">
      <button data-key="pop" data-val="dojoMenu" id="dojoTask" aria-controls="dojoMenu">
        <span id="dojoName"></span><span id="dojoCount"></span>${icon("down")}
      </button>
      ${button("dojo", "reset", "重置|Reset", "rotate")}
      <div id="dojoMenu" class="glass popup" hidden>
        <div class="dojoLine">${bi("当前布局|Layout")}<b id="layoutIndex"></b></div>
        <div class="dojoPages">
          ${button("dojo", "previous", "上一局|Previous", "back")}
          ${button("dojo", "random", "随机布局|Randomize", "shuffle")}
          ${button("dojo", "next", "下一局|Next", "next")}
        </div>
        <div class="dojoLine">${bi("切换任务|Switch task")}<span>RoboDojo</span></div>
        <div class="dojoChoices">${Object.entries(dojoNames).map(([k, title]) => button("dojo", k, title)).join("")}</div>
      </div>
    </div>`);
  host.classList.add("withDojo");
}
function drawDojo(a, prev) {
  if (!get("dojo")) mountDojo();
  const waiting = a.status === "starting", lost = a.status === "lost";
  const ready = a.status === "live" && a.canChangeTask;
  const count = a.layouts && !waiting ? (a.layout + 1) + " / " + a.layouts : "…";
  const task = dojoNames[a.task];
  setBi(get("dojoName"), task);
  get("layoutIndex").textContent = get("dojoCount").textContent = count;
  const open = get("dojoTask");
  open.title = "仿真任务 · Simulation task · " + task.replace("|", " · ") + " · " + count;
  open.setAttribute("aria-label", open.title);
  const reset = raw("dojo", "reset");
  const resetText = lost ? "重连|Retry" : waiting && a.transition === "reset" ? "重置中|Resetting" : "重置|Reset";
  if (reset.dataset.caption !== resetText) {
    reset.innerHTML = icon("rotate") + bi(resetText);
    reset.dataset.caption = resetText;
  }
  reset.title = lost ? "重新启动当前任务 · Restart task" : "恢复当前布局和机器人初始姿态 · Reset this layout and robot";
  reset.setAttribute("aria-label", resetText.replace("|", " · "));
  reset.disabled = !a.canChangeTask;
  reset.classList.toggle("pending", waiting);
  for (const b of all(".dojoChoices button")) {
    const current = b.dataset.val === a.task;
    b.disabled = current || !a.canChangeTask;
    b.classList.toggle("active", current);
    b.setAttribute("aria-pressed", String(current));
  }
  for (const b of all(".dojoPages button")) b.disabled = !ready || a.layouts < 2;
  document.title = task.split("|")[0] + " · Tron2 GUI";
  if ((waiting || lost) && prev?.status !== a.status) {
    for (const img of all(".photo img")) {
      img.onload = null;
      delete img.dataset.serial;
    }
    loadedSince = loadedSets = 0;
    decodedFps = null;
  }
}
function cloudStats(v) {
  show("cloudQuality", !!v.realCloud);
  for (const b of all("#cloudQuality button")) {
    const active = (b.dataset.val === "clean") === !!v.enhanced;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  }
  const stat = get("cloudStat");
  stat.textContent = "点云 Cloud · " + (v.cloudFps || 0) + " FPS · " + v.points.toLocaleString() + " pts";
  stat.title = "点云发布帧率 · Published point clouds · Δt " + (v.skew ?? "—") + " ms";
  if (v.realCloud && v.enhanced) {
    const n = v.sdkDepth?.length || 0, moving = v.movingDepth?.length || 0;
    stat.title += `\n原厂滤波 / RealSense SDK · ${n}　运动直通 / Motion bypass · ${moving}`;
  }
}
function connectionLabel(a) {
  const badge = get("connection");
  const text = !a ? "选择连接|Connect" : a.executing ? "真机执行中|Robot executing" : a.real ?
    ({live:"真机已连接|Robot", starting:"连接真机中|Connecting", stale:"等待反馈|Waiting", lost:"真机未连接|Retry robot"})[a.status] :
    a.gpuUnavailable ? "无空闲显卡|No GPU available" :
    ({live:"仿真已连接|Isaac Lab", starting:"仿真启动中|Starting Isaac", stale:"等待反馈|Waiting", lost:"仿真已断开|Isaac offline"})[a.status];
  const fps = a?.fps && state.vision.status === "live" ? " · " + a.fps + " FPS" : "";
  badge.title = (a?.real ? "头部相机接收 · Head input" : "仿真接收 · Isaac input") + fps +
    (fps && decodedFps !== null ? " · 浏览器解码 · Browser " + decodedFps + " FPS" : "");
  const rate = a?.real && fps && state.vision.cloud ?
    " · " + a.fps + " RGB / " + (state.vision.cloudFps || 0) + " 3D" : fps;
  if (a?.real && fps) badge.title += " · 点云发布 Cloud " + (state.vision.cloudFps || 0) + " FPS";
  if (a && !a.real && a.hz != null) {
    badge.title += " · 关节反馈 Joints " + a.hz + " Hz";
    if (fps && a.videoLagMs != null)
      badge.title += " · 画面落后关节 Video behind joints " + a.videoLagMs + " ms";
  }
  badge.innerHTML = "<i></i>" + bi(text + rate) + icon("down");
  badge.classList.toggle("active", a?.status === "live");
  badge.classList.toggle("real", !!a?.real);
}
function drawSources(s, prev) {
  const d = s.sources;
  if (!d) return;
  if (prev && prev.sources?.generation !== d.generation) {
    clearTimeout(sendTimer);
    queuedAxes = {};
    sendTimer = 0;
    heldAxis = null;
    loadedSince = loadedSets = 0;
    decodedFps = null;
    if (!s.vision.stamp) for (const img of all(".photo img")) {
      img.onload = null;
      img.removeAttribute("src");
      delete img.dataset.serial;
    }
    if (!s.io?.task) document.title = "Tron2 GUI";
  }
  show("sourceBox", true);
  show("offline", false);
  if (get("dojo")) show("dojo", !!s.io?.task);
  host.classList.toggle("withDojo", !!s.io?.task);
  connectionLabel(s.io);
  for (const b of all("#sourceMenu button")) {
    const key = b.dataset.val;
    b.disabled = d.busy || (key === d.current && s.io?.status !== "lost");
    b.hidden = (["sim","startSim","stopSim"].includes(key) && d.simAvailable === false) ||
      (key === "robot" && d.robotAvailable === false) ||
      (key === "startSim" && d.running) || (key === "stopSim" && !d.running);
  }
  const real = d.current === "robot";
  const info = get("sourceDetail");
  info.hidden = !real;
  if (real) {
    setBi(info, d.writable ? "真机控制|Robot control" : "只读|Read only");
    if (d.cameraError) info.append(document.createTextNode(" · " + d.cameraError));
  }
  show("selfFilter", !!s.io);
  raw("cam","selfPoints").classList.toggle("active", !!s.vision.selfPoints);
  show("desk", real);
  for (const el of all("#worldPanel > section:not(#desk):not(#projectBar)")) el.hidden = real;

  if (!real) return;
  const t = d.table;
  if (prev?.sources?.generation !== d.generation || JSON.stringify(t) !== JSON.stringify(prev?.sources?.table))
    [t.height,t.edge,t.yaw].forEach((v,i) => get("desk"+i).value = v);
  setBi(raw("table","toggle"), t.enabled ? "关闭|Disable" : "开启|Enable");
  for (const b of all("#desk button")) b.disabled = d.busy || s.page === "teach";
  raw("table","fit").hidden = d.cameraAvailable === false;
  setBi(get("deskNote"), ({
    sampling:"正在采集头部深度|Sampling head depth", fitting:"正在拟合桌面|Fitting table",
    ready:"已应用于显示和规划|Used for display and planning",
    failed:"未识别，保留原设置|No reliable fit · Kept settings",
    disabled:"桌面已关闭|Table disabled"
  })[d.fit] || "基座参考系|Base frame");
}
function drawIsaac(a) {
  if (state.sources) return connectionLabel(a);
  const title = {
    starting: a.transition === "switch" ? "切换任务中|Switching task" :
      a.transition === "reset" ? "恢复本局中|Resetting layout" :
      ["previous", "next", "random"].includes(a.transition) ? "加载布局中|Loading layout" :
      "仿真启动中|Starting Isaac Lab",
    lost: a.gpuUnavailable ? "无空闲显卡|No GPU available" : "仿真已断开|Isaac disconnected",
    stale: "等待仿真反馈|Awaiting feedback",
    live: a.rtf ? "Isaac 仿真 · " + a.rtf + "×|Isaac Lab · " + a.fps + " FPS" : "仿真已连接|Isaac connected",
  };
  const badge = get("offline");
  badge.innerHTML = "<i></i>" + bi(title[a.status]);
  badge.classList.toggle("live", a.status === "live");
  badge.dataset.key = "lab";
  badge.dataset.val = "camera";
  badge.title = a.status !== "live" ? title[a.status].replace("|", " · ") :
    "关节反馈 · Joint feedback · " + a.hz + " Hz" +
    (decodedFps !== null && state.vision.status === "live" ? " · 浏览器加载 · Browser " + decodedFps + " FPS" : "");
}
// Feedback may arrive between pointerdown and click. Keep the button and
// its label mounted until the action actually changes.
function drawPlanButton(plan, s) {
  const exit = s.status === "invalid_start" && (!s.dual || s.contact?.includes("base_Link")) && s.count > 0;
  const planning = s.status === "planning";
  plan.disabled = !s.count && !planning;
  plan.hidden = s.scheduled || !(exit || planning ||
    ["preview", "timeout", "review_failed", "failed"].includes(s.status));
  const label = planning ? "取消规划|Cancel plan" :
    exit ? "规划到目标|Plan to target" : "规划路径|Plan path";
  if (plan.dataset.label !== label) {
    plan.dataset.label = label;
    setBi(plan, label);
    plan.title = label.replace("|", " · ");
  }
}

function drawRunButton(run, s, a, direct, adjusting, teach) {
  const label = adjusting ? "调节中|Adjusting" :
    a.planning ? "取消规划|Cancel planning" :
    a.busy && a.real ? (a.canStop ? "停止发送|Stop stream" : "执行中|Executing") :
    a.busy ? "停止动作|Stop motion" :
    teach && a.real ? "返回工作空间规划|Plan in Workspace" :
    teach ? "发送示教姿态|Apply teaching pose" :
    direct ? (s.dual ? "执行双臂|MoveJ" : "执行关节|MoveJ") : "执行路径|Run path";
  if (run.dataset.label !== label) {
    run.dataset.label = label;
    setBi(run, label);
  }
  run.disabled = a.real && a.busy && !a.planning && !adjusting ? !a.canStop :
    adjusting || a.status !== "live" || (!a.busy && !(direct ? a.jointReady : a.available));
}

function jawOnDesk(s) {
  return s.status === "invalid_start" && s.contact?.includes("desk") && !s.contact.includes("desk_jaw_limit") && /grasper_[LR]_jaw_/.test(s.contact);
}

function motionFailure(error) {
  if (error.startsWith("Preset collision:") && error.includes("base_Link") && /D405_|plate_/.test(error))
    return "腕相机或支架靠近机身，请规划分离路径 · Plan a separating path";
  if (error.startsWith("Preset collision:") && /D405_|plate_|wrist_|grasper_/.test(error) && !error.includes("desk"))
    return "预设未执行，请先预览分离 · Preview separation first";
  if (error === "Jaw outside tabletop recovery range") return "夹指超出桌面退出范围 · Check table height";
  if (error === "No vertical lift found") return "未找到竖直抬升路径 · No vertical lift found";
  if (!error.startsWith("MoveJ rejected by controller")) return error;
  const wrist = error.match(/coupled limits for (right|left)_arm .*?actual=([\d.e+-]+), limit=([\d.e+-]+)/i);
  if (!wrist) return "控制器拒绝 MoveJ · 展开查看原始回包";
  const side = wrist[1] === "right" ? "右" : "左";
  return `控制器拒绝 MoveJ · ${side}腕耦合超限（${wrist[2]} > ${wrist[3]}）`;
}

let pendingRun = null;
function drawMotionFeedback(s) {
  const panel = get("moveError");
  const a = s.hardware;
  const changed = panel.dataset.generation !== String(s.sources?.generation);
  if (changed || !a || (a.executing && !a.error)) {
    panel.hidden = true;
    panel.open = false;
    panel.dataset.generation = String(s.sources?.generation);
  }
  if (a?.error?.startsWith("Preset collision:") && a.available) panel.hidden = true;
  else if (a?.error) {
    const detail = panel.querySelector("div");
    if (panel.hidden || detail.textContent !== a.error) {
      panel.querySelector("summary").textContent = "上次指令 · " + motionFailure(a.error);
      detail.textContent = a.error;
      panel.hidden = false;
    }
  }
  if (pendingRun && (changed || !a || a.busy || a.mountReview || a.error !== pendingRun.error)) {
    clearTimeout(pendingRun.timer);
    pendingRun = null;
    get("toast").hidden = true;
  }
}

function drawLink(s) {
  drawMotionFeedback(s);
  drawDiagnostics(s);
  const l = s.link,
    live = l.connected,
    m = l.demo;
  const title =
    s.robotPath && !live
      ? "连接真机|Connect robot"
      : !live
        ? m
          ? "离线仿真|Offline simulation"
          : "未连接|Disconnected"
        : m
          ? "模拟反馈|Mock feedback"
          : "实时同步|Live sync";
  get("offline").innerHTML = "<i></i>" + bi(title) + icon("down");
  get("offline").classList.toggle("live", live);
  show("isaacPanel", !!s.io);
  show("deviceTools", !!s.io && s.page !== "teach");
  if (s.io) {
    const a = s.io, teach = s.page === "teach";
    drawIsaac(a);
    const run = raw("isaac", "run");
    const adjusting = !a.armRunning && Object.keys(a.quick).length > 0;
    const direct = a.real && !teach && s.status === "joint_target";
    for (const button of all("#simPresets button")) {
      button.disabled = !(a.real ? a.canPreset : a.canAdjust) || a.busy;
      button.classList.toggle("active", a.preset === button.dataset.val);
    }
    drawRunButton(run, s, a, direct, adjusting, teach);
    raw("isaac", "sync").disabled = a.busy || a.status !== "live" || (a.real && teach);
    if (a.real) {
      const note = get("isaacNote");
      setBi(note, teach ? "编辑后返回工作空间|Return to Workspace after editing" : a.busy && !a.planning && !adjusting ? "正在执行|Executing" : a.status === "lost" ? "点击顶栏重新连接|Reconnect from toolbar" : a.status !== "live" ? "等待真机反馈|Waiting for robot" :
        !s.sources.writable ? "只读连接|Read only" :
        a.busy ? "正在执行|Executing" :
        a.mode === "checking" ? "读取控制状态|Checking controller" :
        a.mode === "ST_IDLE" ? "主控空闲，请切到上层开发模式|ST_IDLE · High Level Dev" :
        a.mode === "mode" ? "请切到上层开发模式|Select High Level Dev" :
        !a.inDev ? "主控未就绪|Controller not ready" :
        ["sampling","fitting"].includes(s.sources.fit) ? "正在更新桌面|Updating table" :
        direct && !a.jointComplete ? "请设置另一臂角度|Set the other arm too" :
        direct && a.mode === "ST_HOLDING" ? "控制器已锁定|Controller held" :
        direct && a.jointReady ? (s.dual ? "双臂角度直达|Both arms · Direct" :
          s.side === "left" ? "左臂角度直达|Left arm · Direct" : "右臂角度直达|Right arm · Direct") :
        direct && a.inDev ? "等待稳定反馈或退出预览|Wait for stable feedback or exit preview" :
        !direct && a.canPreset && jawOnDesk(s) ? "双臂预设可尝试先抬手复位|Use Prepare or Park to lift clear" :
        !direct && a.outsideLimits && a.canPreset ? "超出规划范围，可用双臂预设|Presets available" :
        !direct && a.outsideLimits ? "当前反馈超出规划范围|Outside planning range" :
        !direct && !a.aligned ? "请同步起点|Sync start" :
        !direct && limxName(s) && !teach ? limxNote(s) :
        !direct && ["no_ik","endpoint_collision","bound","invalid_start","solving","planning","timeout","failed"].includes(s.status) ? statusLabels[s.status] :
        !direct && a.check === "no_path" && s.status === "preview" ?
          (s.ikSource === "slsqp" ? "SQP 已找到逆解，待规划|SQP solved · Plan path" : "已有逆解，待规划|IK solved · Plan path") :
        a.check && a.check !== "checked" ? checkNames[a.check] || checkNames.failed :
        "真机控制|Robot control");
      note.hidden = !!a.error;
    } else {
      get("isaacNote").hidden = false;
      setBi(get("isaacNote"), a.gpuUnavailable ? "无空闲显卡，请手动重连|No GPU available · Retry manually" :
      a.status === "lost" ? (a.task ? "请在顶栏重连|Retry from the toolbar" : "请重新启动仿真|Restart the simulator") :
      a.status !== "live" ? "等待仿真反馈|Awaiting feedback" :
      a.motionError ? "仿真控制器拒绝动作|" + a.motionError : presetMessage(a) ? presetMessage(a) :
      !a.busy && a.armReceipt?.includes("skipped") ? "上次目标已接近，原厂跳过动作|Last MoveJ skipped · Target already close" :
      a.busy && ["MoveJ","MoveP","MoveL","ServoJ"].includes(a.armMode) ? "仿真双臂控制中|" + a.controller + " · " + a.armMode :
      adjusting ? "完成后更新起点|Syncing on completion" : a.busy ? "正在仿真执行|Running in Isaac Lab" :
      a.outsideLimits ? "仿真姿态超出规划限位，起点未更新|Sim pose outside limits · Start not updated" :
      teach ? "仅仿真 · 关节运动|Simulation only · MoveJ" :
      !a.aligned && s.source === "isaac" ? "姿态稳定后自动同步起点|Auto-syncing when settled" :
      a.status === "live" && !a.aligned ? "起点有变化，请先同步|Sync the changed start first" :
      limxName(s) ? limxNote(s) :
      collisionLabel(s) || stationaryNote(s) || (a.controller ? "仅仿真 · 双臂|Simulation · " + a.controller : "仅仿真 · 跟随规划轨迹|Simulation only · Follow planned path"));
    }
  }
  const visible = (k, yes) => (connButton(k).hidden = !yes);
  visible("connect", !live);
  visible("disconnect", live);
  connButton("connect").disabled =
    s.dual ||
    s.fixtures.items.length > 0 ||
    s.page === "teach" ||
    s.profile !== "current" ||
    !get("program").hidden;
  setBi(
    connButton("connect"),
    m
      ? "启动模拟同步|Start mock sync"
      : s.robotPath
        ? "连接并同步|Connect and sync"
        : "连接并只读|Connect read-only",
  );
  setBi(
    get("device"),
    m
      ? "内存模拟器 · 不连接设备|Local emulator · No hardware connection"
      : "TRON2 · 启动时指定的控制器|Configured controller",
  );
  get("feedback").innerHTML = l.q.length
    ? "<b>TRON2 · " +
      l.version +
      " · " +
      (l.stable ? "静止 · Stable" : "更新中 · Updating") +
      "</b>" +
      ["左 L", "右 R", "头 H"]
        .map(
          (k, i) =>
            "<div>" +
            k +
            "　" +
            l.q
              .slice(7 * i, 7 * i + 7)
              .map((x) => fmt(x, 1) + "°")
              .join("　") +
            "</div>",
        )
        .join("") +
      "<div>夹爪 · Grippers　" +
      l.claws.map((v) => fmt(v, 1) + "%").join("　") +
      "</div>"
    : "";
  show("feedback", l.q.length);
  setBi(
    get("gate"),
    !live && connButton("connect").disabled
      ? "请切回工作空间和当前限位|Use Workspace and current limits"
      : s.robotPath
        ? live
          ? "起点来自真机反馈|Start from robot feedback"
          : "单臂轨迹控制|Single-arm path control"
        : gates[l.gate],
  );
  setBi(
    get("hardwareNote"),
    m
      ? "同步只更新规划起点。轨迹预览在底部。|Sync updates the start. Preview trajectories below."
      : s.robotPath
        ? "在工作空间确认后才发送轨迹|Motion requires confirmation in Workspace"
        : "仅查询关节与夹爪。只读频率不代表可用控制频率。|Joint and gripper reads only. Control rate untested.",
  );
}
const simNames = {
  starting: "正在准备|Preparing simulation",
  running: "模拟执行中|Simulating",
  settling: "等待停稳|Checking standstill",
  arrived: "已到达 · 起点已更新|Arrived · Start updated",
  stopped: "模拟已停止|Simulation stopped",
  timeout: "模拟反馈超时|Feedback timeout",
  tracking: "模拟跟踪异常|Tracking fault",
  endpoint: "夹爪终点偏差超限|Goal tolerance missed",
  blocked: "模拟路径复核失败|Motion check failed",
  detached: "页面连接中断|Viewer disconnected",
  invalid: "模拟状态未确认|State unconfirmed",
};
const simulate = (
  action,
  rev = state.revision,
  percent = state.chart?.percent ?? state.simulation.run?.percent,
) => send("simulate", [action, rev, percent]);
let simPress = null;
const simHold = get("simHold");
function releaseSimulation() {
  if (!simPress) return;
  clearTimeout(simPress.timer);
  simPress = null;
  simHold.classList.remove("pressing");
  simulate("release");
}
simHold.onpointerdown = (e) => {
  if (e.button !== 0 || !e.isTrusted || simPress || !state.simulation.available || !document.hasFocus())
    return;
  const rev = state.revision,
    pct = state.chart.percent;
  simHold.setPointerCapture(e.pointerId);
  simHold.classList.add("pressing");
  simulate("press", rev, pct);
  simPress = {
    rev,
    pct,
    timer: setTimeout(() => {
      if (!document.hasFocus() || document.hidden || get("timing").hidden || !state.simulation.available)
        return releaseSimulation();
      simPress = null;
      simHold.classList.remove("pressing");
      simulate("start", rev, pct);
    }, 1580),
  };
};
simHold.onpointermove = (e) => {
  if (simPress && !simHold.contains(document.elementFromPoint(e.clientX, e.clientY))) releaseSimulation();
};
simHold.onpointerup = simHold.onpointercancel = simHold.onlostpointercapture = releaseSimulation;
window.addEventListener("blur", releaseSimulation, { signal: lifecycle.signal });
document.addEventListener(
  "visibilitychange",
  () => {
    if (document.hidden) releaseSimulation();
  },
  { signal: lifecycle.signal },
);
function drawSimulation(s) {
  const { active, run: r, record, available } = s.simulation;
  if (
    simPress &&
    (!available || get("timing").hidden || simPress.rev !== s.revision || s.chart?.percent !== simPress.pct)
  )
    releaseSimulation();
  host.classList.toggle("executing", active);
  for (const el of all("header nav,#offline,.profile,#modes,aside > :not(#monitor)")) el.inert = active;
  show("monitor", active);
  show("simHold", s.link.demo && !s.io);
  simHold.disabled = !available;
  show("simHint", s.link.demo && !available);
  if (!available)
    setBi(
      get("simHint"),
      s.link.connected
        ? "请先断开模拟同步|Disconnect mock sync first"
        : s.duration > 600
          ? "最长支持 600 秒|Maximum duration 600 s"
          : "请只保留一个离线页面|Use one offline viewer",
    );
  host.querySelector(".lastLog").hidden = !record;
  if (s.notice === "simUnavailable") toast("暂时无法模拟，请检查连接和路径|Check session and path");
  if (s.notice === "simExpired") toast("确认已失效，请重新长按|Hold again to confirm");
  show("runBar", !!r);
  if (!r) return;
  const cmd = (k) => host.querySelector('#runLine [data-val="' + k + '"]');
  cmd("stop").hidden = !active;
  cmd("dismiss").hidden = active;
  cmd("log").hidden = active || !record;
  cmd("replan").hidden = active || !r.stable || ["arrived", "invalid"].includes(r.status);
  get("runBar").classList.toggle("alert", active ? r.warning : r.status !== "arrived");
  setBi(get("runName"), simNames[r.status]);
  get("runClock").textContent = r.time.toFixed(2) + " / " + r.duration.toFixed(2) + " s";
  get("runTrack").firstChild.style.width = (100 * r.time) / r.duration + "%";
  const errors = Object.values(r.goal_errors);
  if (errors.length) {
    const mm = Math.max(...errors.map((x) => x.position_mm)).toFixed(3),
      deg = Math.max(...errors.map((x) => x.orientation_deg)).toFixed(3);
    setBi(get("runPeak"), "终点 " + mm + " mm · " + deg + "°|Goal error");
  } else setBi(get("runPeak"), "峰值 " + r.peak.toFixed(2) + "°|Peak error");
  if (!active) return;
  get("simRate").textContent = r.kind + " · " + r.percent + "%";
  get("simError").textContent = r.error === null ? "—" : r.error.toFixed(3) + "°";
  get("simTick").textContent = r.tick;
  get("simJoints").innerHTML = r.reference
    .map((q, i) => {
      const v = r.measured[i],
        lost = r.error === null;
      const arm = s.dual ? (i < 7 ? "L" : "R") : s.side === "left" ? "L" : "R";
      return (
        '<div class="simRow"><b>' +
        arm +
        " · J" +
        (1 + (i % 7)) +
        "</b><span>" +
        q.toFixed(2) +
        "°</span><span>" +
        (lost ? "—" : v.toFixed(2) + "°") +
        "</span><span>" +
        (lost ? "—" : Math.abs(q - v).toFixed(3) + "°") +
        "</span></div>"
      );
    })
    .join("");
  for (const b of all("#monitor .buttons button")) b.disabled = !!r.fault || r.status !== "running";
  setBi(
    get("simFault"),
    r.fault === "drop"
      ? "已模拟反馈中断|Feedback interrupted"
      : r.fault === "stall"
        ? "已模拟关节卡滞|Joint motion stalled"
        : "仅影响本次离线模拟|This offline run only",
  );
}
function trajectory(action, value = null) {
  if (state?.chart) send("trajectory", [state.revision, state.chart.percent, action, value]);
}
get("derivative").onchange = (e) => trajectory("curve", +e.target.value);
function drawTiming(s) {
  const time = get("pathTime");
  time.hidden = !s.chart || !s.kind || !Number.isFinite(s.duration) || s.duration <= 0 ||
    s.status === "joint_target" || s.simulation.active || s.inspecting !== null ||
    s.vision.inspect || s.program.current >= 0 || !get("program").hidden;
  if (time.hidden) {
    get("timing").hidden = get("curves").hidden = true;
    return;
  }
  // Offline planning has no device controls. Keep speed and export accessible there too.
  const parent = get(s.io ? "executeRow" : "actions");
  if (time.parentElement !== parent) parent.insertBefore(time, s.io ? raw("isaac", "run") : null);
  const c = s.chart;
  const nativePose = c.mode === "MoveP" || c.mode === "MoveL";
  const seconds = n => Number(n.toFixed(2)) + " s";
  const duration = seconds(s.duration);
  if (time.dataset.duration !== duration) {
    time.dataset.duration = duration;
    setBi(time, duration + "|预计 · Est.");
    time.title = "预计执行时间 · Estimated duration " + duration + " · 调速与导出 · Speed and export";
    time.setAttribute("aria-label", time.title);
  }
  if (get("timing").hidden) return;
  get("eta").textContent = s.duration.toFixed(2) + " s";
  setBi(get("timing").querySelector("strong"), nativePose
    ? "请求用时|Requested duration" : "轨迹速度|Trajectory speed");
  for (const b of all('[data-key="scale"]')) {
    const pct = +b.dataset.val;
    b.classList.toggle("active", pct === c.percent);
    // Match the native planner's whole 300 Hz ticks. Show the returned duration beside Run path.
    b.textContent = nativePose ? seconds(Math.ceil(30000 / pct) / 300) : pct + "%";
  }
  const n = c.times.length - 1;
  get("review").innerHTML = nativePose
    ? bi("原厂规划 · Tron2 GUI 未检查碰撞|LimX · No Tron2 GUI collision checks")
    : bi("✓ 限位与碰撞采样复核通过|Limits and sampled collisions checked") +
    bi(n + " 段|" + n + (n === 1 ? " segment" : " segments"));
  get("peakTitle").innerHTML =
    bi("采样峰值 / 仿真上限|Sampled peak / simulation limit") +
    (nativePose ? "LimX " + c.mode : bi(
      {
        spline: "连续绕行|Smooth detour",
        stops: "折点停稳|Stop at corners",
        direct: "同步直连|Synchronized",
      }[c.mode],
    ));
  get("extrema").innerHTML = quantities
    .slice(1)
    .map((q, i) => "<div>" + bi(q) + "<b>" + c.peaks[i] + "</b><small> / " + c.caps[i] + "</small></div>")
    .join("");
}
let lab = "",
  fixtureKey = "",
  orderBy = -1,
  orderDir = 1,
  latestImages,
  expanded = "head";
const raw = (k, v) => host.querySelector('[data-key="' + k + '"][data-val="' + v + '"]');
function switchLab(name) {
  if (!get("program").hidden) drawer(false);
  if (lab === "camera" && !state.io) send("vision", ["close", null]);
  lab = lab === name ? "" : name;
  if (lab !== "world" && state.fixtures.focus >= 0) send("obstacle", ["clearSelection", -1]);
  if (lab) document.body.classList.remove("folded");
  if (lab === "camera" && state.vision.available && state.vision.status === "off" && !state.vision.live)
    send("vision", ["start", null]);
  show("worldPanel", lab === "world");
  show("cameraPanel", lab === "camera");
  host.querySelector("aside").classList.toggle("lab", !!lab);
  drawLab(state);
  videoEditor.sync();
}
let anchor = null,
  preview = null,
  scoresKey = "",
  qualityRev = -1,
  hoverTimer;
function inspectRow(index) {
  if (!get("quality").open || qualityRev !== state.revision) return;
  preview = index;
  send("inspectIK", [qualityRev, index, anchor]);
}
get("quality").addEventListener("close", () => {
  clearTimeout(hoverTimer);
  send("inspectIK", [qualityRev, null, null]);
  anchor = preview = null;
});
get("choicesTable").addEventListener("pointerover", (e) => {
  const row = e.target.closest(".ikrow");
  if (!row || e.pointerType === "touch") return;
  clearTimeout(hoverTimer);
  hoverTimer = setTimeout(() => inspectRow(+row.dataset.val), 80);
});
get("choicesTable").addEventListener("pointerleave", () => {
  clearTimeout(hoverTimer);
  if (preview !== null) inspectRow(null);
});
const slider = get("browse").querySelector("input");
slider.oninput = () => {
  inspectRow(+slider.value - 1);
  get("browse").querySelector("output").textContent = slider.value + " / " + state.count;
};
slider.onchange = () => {
  inspectRow(null);
  send("solution", +slider.value - 1);
};
function redrawScores(s) {
  if (!get("quality").open) return;
  if (
    qualityRev !== s.revision ||
    !s.scores.length ||
    lab ||
    !get("program").hidden ||
    s.dual ||
    s.vision.inspect ||
    s.program.current >= 0
  ) {
    get("quality").close();
    return;
  }
  const entries = s.scores.map((r, i) => [i + 1, ...r, s.peaks[i]]);
  const key = [qualityRev, orderBy, orderDir, s.count].join("/");
  if (scoresKey !== key) {
    scoresKey = key;
    if (orderBy === -1) {
      // Equal-weight ordinal ranks. Do not let units determine priority.
      const cost = entries.map((row) =>
        entries.reduce(
          (sum, b) => sum + [1, 2, 3, 4, 5].filter((i) => (i <= 3 ? b[i] > row[i] : b[i] < row[i])).length,
          0,
        ),
      );
      entries.sort((a, b) => cost[a[0] - 1] - cost[b[0] - 1]);
    } else entries.sort((a, b) => (a[orderBy] - b[orderBy]) * orderDir);
    get("choicesTable").innerHTML = entries
      .map(
        (row) =>
          '<button class="ikrow" data-key="ikrow" data-val="' +
          (row[0] - 1) +
          '">' +
          row.map((v, i) => "<span>" + fmt(v, i === 1 ? 5 : 2) + "</span>").join("") +
          "</button>",
      )
      .join("");
    get("ranking").innerHTML = [
      "解|IK",
      "可操作度|Volume m³",
      "限位余量|Margin °",
      "间隙|Gap mm",
      "总位移|Travel °",
      "最大单轴|Peak °",
    ]
      .map((l, i) => button("sort", i, l + (i === orderBy ? (orderDir === 1 ? " ↑" : " ↓") : "")))
      .join("");
  }
  raw("balance", "").classList.toggle("active", orderBy === -1);
  raw("balance", "").title = "五项指标名次等权 · Equal weight across five ranks";
  raw("anchor", "").classList.toggle("pinned", anchor !== null);
  raw("anchor", "").disabled = s.link.connected || s.count < 2;
  setBi(
    raw("anchor", ""),
    anchor === null ? "固定所选解叠加|Pin selected overlay" : "取消固定 #" + (anchor + 1) + "|Unpin overlay",
  );
  for (const row of all(".ikrow")) {
    row.classList.toggle("active", +row.dataset.val === s.index);
    row.classList.toggle("pinned", +row.dataset.val === anchor);
  }
  if (!slider.matches(":active")) {
    slider.max = s.count;
    slider.value = s.index + 1;
    get("browse").querySelector("output").textContent = s.index + 1 + " / " + s.count;
  }
  setBi(get("iklabel"), "选中解|Selected IK");
  raw("choose", "").disabled = !entries.length || s.status === "planning" || (s.status === "invalid_start" && s.dual && !s.contact?.includes("base_Link"));
}

let nearKey = "",
  refKey = "";
function drawNearby(s) {
  const n = s.nearby;
  const key = JSON.stringify([s.revision, n, lab]);
  if (nearKey === key) return;
  nearKey = key;
  let html = n.undo ? button("near", "undo", "恢复原目标|Undo target change", "back") : "";
  if (n.available && !lab) {
    if (n.state === "searching") html += button("near", "cancel", "搜索中 · 取消|Searching · Cancel");
    else if (n.state === "ready" && n.rows.length) {
      html +=
        '<div class="nearTitle">' + bi("附近目标 · 点击采用|Nearby targets · Click to apply") + "</div>";
      for (const [i, r] of n.rows.entries()) {
        const axis = ["X", "Y", "Z", "Pitch", "Yaw", "Roll"][r.axis],
          unit = r.axis < 3 ? " cm" : "°";
        const label = ["前伸", "横向", "高度", "俯仰", "偏航", "横滚"][r.axis];
        const from = s.goal[r.axis],
          delta = r.delta > 0 ? "+" + r.delta : r.delta;
        const goal = fmt(from) + " → " + fmt(from + r.delta) + unit;
        html +=
          '<button class="option" data-key="near" data-val="' +
          i +
          '">' +
          bi(label + " " + delta + unit + "|" + axis + " " + goal) +
          bi(r.direct ? "直连通过|Direct path" : "仅终点|Endpoint only") +
          "</button>";
      }
    } else {
      if (n.state === "ready")
        html += bi("±10 cm、±15° 内未找到单轴建议|No single-axis alternative in range");
      if (n.state === "failed") html += bi("搜索出错|Search error");
      html += button("near", "search", "搜索附近可行姿态|Find nearby poses", "focus");
    }
  }
  get("near").innerHTML = html;
  show("near", !!html);
}
function drawReference(m) {
  const visible = m.compare && m.conditions.length === 2;
  show("refEditor", visible);
  if (!visible) {
    refKey = "";
    return;
  }
  const k = JSON.stringify([m.conditions, m.frozen]);
  if (k === refKey) return;
  refKey = k;
  const [a, b] = m.conditions;
  get("conditions").innerHTML = [a, b]
    .map(
      (v, i) =>
        "<div>" +
        bi(
          i
            ? m.frozen
              ? "对照 · 已固定|Pinned reference"
              : "对照 · 跟随|Linked reference"
            : "当前|Selected",
        ) +
        "<span>" +
        (v.side === "left" ? "左 L" : "右 R") +
        " · " +
        profileNames[v.profile] +
        " · " +
        fmt(v.offset) +
        " mm<br>PYR " +
        v.pyr.map((x) => fmt(x) + "°").join(" / ") +
        "</span></div>",
    )
    .join("");
  get("rSide").value = b.side;
  get("rProfile").value = "keep";
  [...b.pyr, b.offset].forEach((v, i) => (get("ref" + i).value = fmt(v, 8)));
}
// Isaac controls are independent of the active arm, IK solution and Teach draft.
const axisDock = get("axisDock");
const dock = get("quickDock");
const presetMenu = get("presetMenu");
const gripMenu = get("gripMenu");
const menus = [dock, gripMenu, presetMenu];
for (const menu of menus) {
  menu.addEventListener("toggle", () => {
    if (menu.open && get("deviceTools").contains(menu)) {
      for (const other of menus) if (other !== menu) other.open = false;
    }
  });
}
host.addEventListener("pointerdown", e => {
  if (!e.target.closest("#deviceTools") && axisDock.parentElement === get("deviceTools")) {
    dock.open = gripMenu.open = presetMenu.open = false;
  }
});
presetMenu.addEventListener("click", e => {
  if (e.target.closest("button")) presetMenu.open = false;
});
const feeds = get("tiles");
const feedRail = get("feedRail");
const pinFeeds = raw("pinFeeds", "");
let pinned = true;
let zoom = "";
function zoomFeed(name) {
  zoom = name;
  for (const k of Object.keys(cameraNames)) {
    const active = k === zoom;
    get("tile" + k).classList.toggle("zoom", active);
    raw("expand", k).setAttribute("aria-expanded", String(active));
  }
}
function layoutFeeds(s) {
  // Reparent the same three images so the workspace and camera tools share
  // the decoded frame, pixel coordinates, and pointer capture.
  const visible = pinned && !!s.vision.stamp;
  if (visible !== (feeds.parentElement === feedRail)) {
    zoomFeed("");
    if (matchMedia("(max-width: 790px)").matches) get("info").hidden = visible;
    if (visible) feedRail.append(feeds);
    else get("depthPick").before(feeds);
    for (const [k, label] of Object.entries(cameraNames)) {
      const tile = get("tile" + k), eye = raw("eye", k);
      tile.classList.remove("expanded");
      (visible ? get("cloudEyes") : tile.querySelector(".line")).append(eye);
      const text = visible ? label : "显示|Show";
      setBi(eye, text);
      eye.title = visible ? "点云来源 · Cloud source · " + text.replace("|", " · ") : "显示 · Show";
      eye.setAttribute("aria-label", eye.title);
    }
  }
  feedRail.hidden = !visible;
  get("cloudEyes").hidden = !visible;
  if (get("feedSettings").hidden) {
    get("info").hidden = true;
    get("feedSettings").hidden = false;
  }
  pinFeeds.classList.toggle("active", pinned);
  pinFeeds.setAttribute("aria-pressed", String(pinned));
  if (!visible) return;
  const live = s.vision.status === "live" && (s.hardware || s.io.status === "live");
  const status = live ? "live" : s.vision.status === "paused" ? "paused" : "stale";
  if (feedRail.dataset.status !== status) {
    feedRail.dataset.status = status;
    const label = { live: "实时|Live", paused: "已定格|Frozen", stale: "等待信号|Waiting" }[status];
    for (const tile of feeds.children) {
      const tag = tile.querySelector(".feedStatus") || document.createElement("span");
      tag.className = "feedStatus";
      setBi(tag, label);
      tile.querySelector(".line").append(tag);
    }
  }
  for (const dot of all("#feedRail .photo i")) if (!s.vision.point) dot.hidden = true;
}
const headImage = get("tilehead").querySelector("img");
const axesQuick = [0, 1, 2, 3].map((i) => get("aux" + i));
let queuedAxes = {}, sendTimer = 0, heldAxis = null;
function clampAxis(i, value) {
  const [lo, hi] = state.io.ranges;
  return Math.min(hi[i], Math.max(lo[i], value));
}
function drawThumb(i, v) {
  const input = axesQuick[i];
  input.value = v;
  const fill = 100 * (input.valueAsNumber - +input.min) / (+input.max - +input.min || 1);
  input.style.setProperty("--fill", fill + "%");
}
function showFeedback(feedback, targets) {
  if (!feedback) return;
  for (const [i, value] of feedback.entries()) {
    const out = get("actual" + i);
    const text = fmt(value, i < 2 ? 1 : 0) + (i < 2 ? "°" : "%");
    if (out.textContent !== text) out.textContent = text;
    if (i >= 2) {
      const goal = targets?.[i-2];
      if (goal == null) {
        delete out.dataset.goal;
        out.title = "指令开度 · Commanded opening";
      } else {
        out.dataset.goal = "→ " + fmt(goal, 0) + "%";
        out.title = "实际开度 → 指令开度 · Actual → Commanded opening";
      }
    }
  }
}
function sendAxes() {
  clearTimeout(sendTimer);
  sendTimer = 0;
  if (state?.io?.canAdjust && Object.keys(queuedAxes).length)
    send("quickControl", Object.fromEntries(Object.entries(queuedAxes).map(([i, value]) =>
      [i, +i < 2 ? value : {opening: value, speed: get("jawSpeed"+i).valueAsNumber,
                          force: get("jawForce"+i).valueAsNumber}])));
  queuedAxes = {};
}
function changeAxes(values, immediate = false) {
  if (!state?.io?.canAdjust) return;
  for (const [i, value] of Object.entries(values)) {
    queuedAxes[i] = clampAxis(i, value);
    drawThumb(i, queuedAxes[i]);
  }
  if (immediate) sendAxes();
  else if (!sendTimer) sendTimer = setTimeout(sendAxes, 55);
}
function drawQuick(s) {
  const a = s.io;
  show("workspaceOpening", !a);
  if (!a) {
    if (s.sources) {
      axisDock.hidden = feedRail.hidden = true;
      get("cameraPanel").classList.remove("isaacCamera");
    }
    return;
  }
  get("cameraPanel").classList.add("isaacCamera");
  layoutFeeds(s);
  const camera = lab === "camera";
  const parent = camera ? get("cameraPanel") : get("deviceTools");
  if (axisDock.parentElement !== parent) {
    parent.prepend(axisDock);
    dock.open = camera;
  }
  axisDock.hidden = !camera && s.page === "teach";
  headImage.draggable = false;
  for (const el of axisDock.querySelectorAll("input,button")) el.disabled = !a.canAdjust;
  const moving = Object.keys(a.quick).length > 0;
  const label = a.status !== "live" ? "未就绪|Not ready" :
    !a.canAdjust ? "暂停|Paused" : moving ? "调节中|Moving" : a.real ? "真机|Robot" : "仿真|Sim";
  setBi(get("quickState"), label);
  if (!a.canAdjust) {
    queuedAxes = {};
    heldAxis = null;
    clearTimeout(sendTimer);
    sendTimer = 0;
  }
  if (!a.feedback || a.status !== "live") {
    for (const out of axisDock.querySelectorAll(".quickRow output")) { out.textContent = "—"; delete out.dataset.goal; }
    return;
  }
  showFeedback(a.feedback, a.clawTargets);
  axesQuick.forEach((input, i) => {
    input.min = Math.ceil(a.ranges[0][i] * 10 - 1e-8) / 10;
    input.max = Math.floor(a.ranges[1][i] * 10 + 1e-8) / 10;
    if (i !== heldAxis && !(i in queuedAxes))
      drawThumb(i, a.quick[i] ?? a.clawTargets?.[i-2] ?? a.feedback[i]);
  });
}
for (const slider of gripMenu.querySelectorAll("input")) {
  slider.oninput = () => {
    slider.nextElementSibling.textContent = slider.value;
    slider.style.setProperty("--fill", slider.value + "%");
  };
  slider.oninput();
}
axesQuick.forEach((input, i) => {
  input.onpointerdown = () => { heldAxis = i; };
  input.oninput = () => changeAxes({ [i]: input.valueAsNumber });
  input.onchange = input.onpointerup = input.onpointercancel = input.onblur = () => {
    heldAxis = null;
    sendAxes();
  };
});
axisDock.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || !state?.io?.canAdjust) return;
  e.stopPropagation();
  const key = b.dataset.aux;
  if (key === "center") changeAxes({ 0: 0, 1: 0 }, true);
  else if (key === "initial") {
    const [pitch, yaw] = state.io.home;
    changeAxes({ 0: pitch, 1: yaw }, true);
  } else {
    const i = +key, n = Number(b.dataset.value);
    changeAxes({ [i]: i < 2 ? axesQuick[i].valueAsNumber + n : n }, true);
  }
});
lifecycle.signal.addEventListener("abort", () => clearTimeout(sendTimer));

function drawLab(s) {
  drawQuick(s);
  const f = s.fixtures,
    item = f.items[f.focus],
    v = s.vision;
  for (const b of all('[data-key="lab"]')) b.classList.toggle("active", b.dataset.val === lab);
  raw("lab", "world").disabled = (s.link.connected && !s.sources) || s.page === "teach" || s.program.current >= 0;
  raw("dual", "").disabled = (s.link.connected && !s.sources) || s.page === "teach";
  show("dual", s.page !== "teach");
  raw("dual", "").classList.toggle("active", s.dual);
  raw("drawer", "").disabled = s.dual;
  show("pairInfo", s.dual);
  if (s.dual) {
    const xyz = s.partner
      .slice(0, 3)
      .map((x) => fmt(x, 1))
      .join(", ");
    setBi(
      get("pairInfo"),
      "双臂 · " +
        (s.side === "left" ? "右" : "左") +
        "臂目标 (" +
        xyz +
        ") cm|Dual · " +
        (s.side === "left" ? "Right" : "Left") +
        (s.hardware ? " goal · Robot" : " goal · Simulation only"),
    );
  }
  show("scoreEntry", !limxName(s) && !lab && !s.dual && !!s.scores.length && s.status !== "planning" && !s.scheduled);
  drawNearby(s);
  redrawScores(s);
  if (s.notice === "depth") toast("此像素没有有效深度，请重新选点|No valid depth · Pick again");
  show("projectBar", s.link.demo);
  if (s.notice === "loaded") toast("场景已恢复，路径需重新验证|Scene restored · Revalidate paths");
  if (s.notice === "project") toast("场景文件不匹配|Invalid or incompatible scene");
  if (s.notice === "geometry")
    toast("几何体无效，请检查单位和尺寸|Invalid object · Check units and dimensions");
  if (lab === "world") {
    const token = JSON.stringify(f);
    if (token !== fixtureKey) {
      fixtureKey = token;
      get("items").innerHTML = f.items
        .map((o, i) => button("item", i, i + 1 + " · " + shapes[o.kind], "", i === f.focus ? "active" : ""))
        .join("");
      show("editObject", !!item);
      if (item) {
        const labels =
          item.kind === "sphere" ? ["Ø"] : item.kind === "cylinder" ? ["Ø", "", "Z"] : ["X", "Y", "Z"];
        item.center.forEach((x, i) => {
          get("obj" + i).value = fmt(x, 3);
          const el = get("size" + i);
          el.value = fmt(item.size[i], 4);
          el.parentElement.hidden = !labels[i];
          el.parentElement.firstChild.nodeValue = labels[i] || "";
        });
        get("objYaw").value = item.yaw;
      }
      setBi(
        get("objectHelp"),
        item
          ? "拖动三维坐标轴，松开后重新计算|Drag the object axes. Recompute on release."
          : "添加或选择一个障碍物|Add or select an obstacle",
      );
    }
  }
  if (!v.stamp) {
    latestImages = null;
    for (const im of all(".photo img")) im.removeAttribute("src");
  }
  if (lab === "camera") {
    const caption = {
      off: "未加载|No frames",
      record: "离线记录|Recorded",
      paused: "已定格|Frozen",
      loading: "正在载入|Loading",
      live: s.hardware ? "实时真机|Live robot" : s.io ? "实时仿真|Live simulation" : "只读画面|Live read-only",
      error: "读取失败，请检查输入和标定|Check source and calibration",
    };
    setBi(
      get("captureStatus"),
      !v.available ? "未配置三路输入|RGB-D source not configured" : caption[v.status],
    );
    if (v.stamp)
      get("captureStatus").append(
        document.createTextNode(" · " + new Date(Number(v.stamp)).toLocaleString("zh-CN", { hour12: false })),
      );
    if (s.sources?.cameraError) get("captureStatus").append(document.createTextNode(" · "+s.sources.cameraError));
    const start = raw("cam", "start");
    start.hidden = ["live", "record"].includes(v.status);
    start.disabled = (!s.io && !!s.sources) || !v.available || v.status === "loading";
    setBi(start, v.live ? "启动只读采集|Start read-only stream" : "载入记录|Load recording");
    if (s.io) {
      setBi(start, "恢复画面|Resume stream");
      start.disabled = (!s.hardware && s.io.status !== "live") || v.status === "loading";
    }
    if (v.status !== "live") loadedSince = 0;
    raw("cam", "freeze").hidden = v.status !== "live";
    raw("cam", "close").hidden = v.status === "off";
    show("cameraTools", !!v.stamp);
    if (v.stamp) {
      setBi(
        get("captureNote"),
        v.inspect
          ? v.within
            ? "拍摄姿态 · 仅供观察|Capture pose · View only"
            : "拍摄姿态超出当前估算限位|Recorded pose outside estimated limits"
          : s.hardware ? "真机反馈|Robot feedback" : s.io && v.status === "live" ? "仿真反馈 · 实时点云|Isaac state · Live cloud"
          : "规划姿态 · 点云固定|Planning pose · Fixed cloud",
      );
      setBi(raw("cam", "inspect"), v.inspect ? "看规划|View plan" : "看拍摄姿态|Capture pose");
      for (const k of Object.keys(cameraNames)) {
        const tile = get("tile" + k);
        tile.classList.toggle("expanded", feedRail.hidden && k === expanded);
        raw("eye", k).classList.toggle("active", v.enabled.includes(k));
        if (!v.point) tile.querySelector("i").hidden = true;
      }
      for (const name of ["cloud", "frusta", "axes"]) raw("cam", name).classList.toggle("active", v[name]);
      for (const b of all("#cloudDensity button")) {
        const step = Number(b.dataset.val);
        b.hidden = !(v.densitySteps || [9, 5, 3]).includes(step);
        b.classList.toggle("active", v.stride === step);
        b.setAttribute("aria-pressed", String(v.stride === step));
        b.title = v.fused ? "仅影响三维显示 · 3D display only" : v.realCloud && v.enhanced && step !== 1 ?
          "夹爪与目标附近优先保留细节 · Adaptive sampling near hands and goals" : step === 1 ? "全部有效深度像素 · 刷新较慢 / All valid depth pixels · Slower updates"
          : `每 ${step} × ${step} 像素采样一次 / Sample every ${step} pixels on each axis`;
      }
      cloudStats(v);
      raw("cam", "use").disabled = !v.point || s.page === "teach";
      setBi(
        get("depthPick"),
        v.point
          ? "桌面坐标 · " + v.point.join(", ") + " cm|XYZ · Table frame"
          : v.status === "live"
            ? "定格后点击图像选点|Freeze before picking"
            : "点击图像读取三维位置|Pick a pixel to read XYZ",
      );
    }
  }
}
// Count complete RGB triplets decoded by this tab. The server rate measures RGB-D reception.
let loadedSince = 0, loadedSets = 0, decodedFps = null;
function imagePacket(msg) {
  let remaining = Object.keys(msg.images).length;
  for (const k of Object.keys(cameraNames)) {
    const tile = get("tile"+k);
    const tag = tile.querySelector(".feedStatus");
    if (tag && msg.telemetry?.status === "live") setBi(tag, msg.images[k] ? "实时|Live" : "等待信号|Waiting");
    if (!msg.images[k]) {
      const img = tile.querySelector("img");
      img.onload = null;
      img.removeAttribute("src");
      videoEditor.frame(k, {});
    }
  }
  latestImages = msg.serial;
  for (const [name, src] of Object.entries(msg.images)) {
    const img = get("tile" + name).querySelector("img");
    img.onload = () => {
      img.dataset.serial = msg.serial;
      videoEditor.frame(name,msg);
      if (--remaining === 0 && Object.keys(msg.images).length===3 && msg.telemetry?.status === "live") {
        const now = performance.now();
        if (!loadedSince || now - loadedSince > 4000) {
          loadedSince = now;
          loadedSets = 0;
          decodedFps = null;
        } else if (++loadedSets && now - loadedSince >= 2000) {
          decodedFps = (1000 * loadedSets / (now - loadedSince)).toFixed(1);
          loadedSince = now;
          loadedSets = 0;
        }
      }
    };
    img.src = src;
  }
}
function reportViewHeight() {
  const height = document.querySelector("#root")?.clientHeight;
  if (height) send("view", ["height", height]);
}
const viewSize = new ResizeObserver(reportViewHeight);
viewSize.observe(document.querySelector("#root"));
ws.addEventListener("open", reportViewHeight);
lifecycle.signal.addEventListener("abort", () => viewSize.disconnect());
let pickingSurface = false;
function armSurface(on) {
  pickingSurface = on;
  const b = raw("surface", "");
  b.classList.toggle("active", on);
  b.setAttribute("aria-pressed", String(on));
  host.classList.toggle("pickingSurface", on);
  get("surfacePad").hidden = !on || !state?.vision.cloud;
  if (on) toast("点云或相机画面选点 · Esc 取消|Click cloud or camera · Esc to cancel");
}
function pickSurface(e, source, serial, area) {
  const r = area.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
  if (!(x >= 0 && x < 1 && y >= 0 && y < 1 && serial)) return;
  armSurface(false);
  send("vision", ["surface", [source, serial, x, y, state.side]]);
}
get("surfacePad").onclick = (e) => {
  if (!pickingSurface) return;
  const canvas = document.querySelector("#root canvas[data-engine]") || document.querySelector("#root canvas");
  if (canvas) pickSurface(e, "cloud", state.vision.cloudFrame, canvas);
};
for (const img of all(".photo img"))
  img.onclick = (e) => {
    if (pickingSurface) {
      if (!state.vision.depths.includes(img.dataset.eye)) {
        toast("该画面没有深度|No depth in this view");
        return;
      }
      pickSurface(e, img.dataset.eye, +img.dataset.serial, img);
      return;
    }
    if (state.vision.status === "live" || +img.dataset.serial !== latestImages) return;
    const r = img.getBoundingClientRect(),
      x = (e.clientX - r.left) / r.width,
      y = (e.clientY - r.top) / r.height;
    if (!feedRail.hidden && lab !== "camera") switchLab("camera");
    for (const dot of all(".photo i")) dot.hidden = true;
    const el = img.nextElementSibling;
    el.style.left = x * 100 + "%";
    el.style.top = y * 100 + "%";
    el.hidden = false;
    send("vision", ["pick", [latestImages, img.dataset.eye, x, y]]);
  };
get("projectFile").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    if (file.size > 5700000) throw Error();
    const doc = JSON.parse(await file.text());
    if (!doc || !["tron2-gui/1", "tron2-studio/1"].includes(doc.schema)) throw Error();
    if (confirm("载入将替换当前起点、目标、场景和任务。继续？\nReplace start, targets, scene and tasks?"))
      send("project", doc);
  } catch {
    toast("场景文件无效|Invalid scene file");
  }
};
function setFixture(floor) {
  const i = state.fixtures.focus,
    kind = state.fixtures.items[i].kind;
  const read = (k) => [0, 1, 2].map((i) => get(k + i).valueAsNumber);
  const pos = read("obj"),
    dims = read("size");
  if (kind === "sphere") dims.fill(dims[0]);
  if (kind === "cylinder") dims[1] = dims[0];
  if (floor) {
    get("obj2").value = dims[2] / 2;
    pos[2] = dims[2] / 2;
  }
  send("obstacle", ["set", i, pos, dims, get("objYaw").valueAsNumber]);
}
get("modelFile").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  e.target.value = "";
  if (file.size > 4000000) {
    toast("文件超过 4 MB|File exceeds 4 MB");
    return;
  }
  const reader = new FileReader();
  reader.onload = () =>
    send("obstacle", [
      "add",
      -1,
      "mesh",
      file.name.split(".").pop().toLowerCase(),
      String(reader.result).split(",")[1],
      get("meshUnit").value,
    ]);
  reader.readAsDataURL(file);
};

// Keep the exact model link names in the expanded diagnostics.
function contactPart(name) {
  if (name === "world" || name === "desk" || name === "desk_jaw_limit") return ["桌面", "Table"];
  if (/^base(_[23])?_Link$/.test(name)) return ["机身", "Base"];
  if (/^head_/.test(name)) return ["头部", "Head"];
  const side = name.match(/_([LR])(?:_|$)/)?.[1];
  if (!side) return ["障碍物", "Obstacle"];
  const [zh, en] = side === "L" ? ["左", "L "] : ["右", "R "];
  const part = name.includes("wrist") ? ["腕", "wrist"] :
    name.startsWith("grasper") ? ["夹爪", "gripper"] :
    /^(D405|plate)_/.test(name) ? ["腕相机", "camera"] :
    name.includes("elbow") ? ["肘", "elbow"] : ["臂", "arm"];
  return [zh + part[0], en + part[1]];
}
function collisionLabel(s) {
  if (!["endpoint_collision", "invalid_start"].includes(s.status) || !s.contact) return "";
  if (s.contact.includes("desk_jaw_limit")) return "夹指超出桌面容差 6 cm|Jaw overlap exceeds 6 cm";
  const parts = s.contact.split(" / ");
  if (parts.length !== 2) return "";
  const [a, b] = parts.map(contactPart);
  const start = s.status === "invalid_start";
  return (start ? "起点" : "终点") + " · " + a[0] + "碰" + b[0] +
    "|" + (start ? "Start" : "End") + " · " + a[1] + " / " + b[1];
}
function stationaryNote(s) {
  if (!s.stationaryContacts?.length) return "";
  const [a,b,depth] = s.stationaryContacts[0];
  const mm = (depth * 1000).toFixed(2) + " mm";
  const [x,y] = [a,b].map(contactPart);
  return x[0] + "与" + y[0] + "静态重叠 " + mm + "|" + x[1] + " / " + y[1] + " · Fixed overlap " + mm;
}
const sideIndex = () => (state.side === "left" ? 0 : 1);
const setBi = (el, label) => {
  el.innerHTML = bi(label);
  if (el.matches('button[data-key="isaac"], button[data-key="cam"]')) {
    el.title = label.replace("|", " · ");
    el.setAttribute("aria-label", el.title);
  }
};
const toast = (msg) => {
  clearTimeout(toastTimer);
  setBi(get("toast"), msg);
  get("toast").hidden = false;
  toastTimer = setTimeout(() => (get("toast").hidden = true), 3500);
};
const show = (id, yes) => (get(id).hidden = !yes);
const fmt = (v, n = 2) => Number(v.toFixed(n)).toString();
const limxNote = s => s.linearReady ? "直线已有解，点击直线查看|MoveL ready · Select to preview" :
  s.status === "ok" ? "仅原厂规划 · Tron2 GUI 不检查碰撞|LimX only · No Tron2 GUI collision checks" :
  s.status === "no_ik" ? "原厂未找到逆解|" + limxName(s) + " · IK failed" :
  statusLabels[s.status] || "原厂规划中|LimX " + limxName(s);
const limxName = s => s.planner === "movep" ? "MoveP" : s.planner === "movel" ? "MoveL" : "";
let targetMode = "pose";
function drawArmEditor(s) {
  const goal = s.armGoal;
  const linear = raw("targetMode","movel");
  raw("targetMode","movep").hidden = linear.hidden = !s.hasMoveP;
  if (linear.dataset.ready !== String(s.linearReady)) {
    linear.dataset.ready = String(s.linearReady);
    setBi(linear, s.linearReady ? "直线有解|LimX MoveL ✓" : "直线|LimX MoveL");
  }
  const editingJoints = !!goal && targetMode === "joints";
  show("targetSwitch", !!goal);
  show("poseEditor", !editingJoints);
  show("armEditor", editingJoints);
  for (const b of all("#targetSwitch button")) {
    const current = editingJoints ? "joints" : limxName(s) ? s.planner : "pose";
    const selected = b.dataset.val === current;
    b.classList.toggle("active", selected);
    b.setAttribute("aria-pressed", String(selected));
  }
  if (!editingJoints) return;
  const disabled = !!s.io?.busy || s.vision.inspect || s.program.current >= 0;
  const label = {joint:"指定角度|Exact angles", ik:"当前逆解|Selected IK", start:"起点角度|Start angles"}[goal.source];
  setBi(get("jointArm"), s.side === "left" ? "左臂|Left arm" : "右臂|Right arm");
  setBi(get("jointBasis"), label);
  for (const el of all("#armEditor input, #armEditor button")) el.disabled = disabled;
  raw("jointBase","ik").disabled = disabled || goal.source !== "joint";
  goal.degrees.forEach((value, i) => {
    const row = get("goalJoint" + i);
    const feedback = s.link.q[(s.side === "right" ? 7 : 0) + i];
    const hint = row.querySelector("label small");
    if (!hint.dataset.name) hint.dataset.name = hint.textContent;
    hint.textContent = s.hardware && Number.isFinite(feedback) ? "实测 " + fmt(feedback, 1) + "°" : hint.dataset.name;
    range(row, value, Math.min(goal.ranges[0][i], value), Math.max(goal.ranges[1][i], value), 1);
    if (s.hardware?.jointReady !== undefined) {
      const num = row.querySelector("input[type=number]");
      num.removeAttribute("min");
      num.removeAttribute("max");
      num.title = "目标 " + fmt(value, 8) + "°";
      row.title = "滑块参考范围 · 数值由 MoveJ 校验 | Slider guide · MoveJ validates input";
    }
  });
  const pos = s.pose.slice(0,3).map(v => fmt(v,2)).join("  ·  ");
  const pyr = s.pose.slice(3).map(v => fmt(v,1) + "°").join("  ·  ");
  const ref = {table:"桌面|Table", base:"基座|Base", tool:"工具|Tool"}[s.frame];
  const point = s.pivot === "grasp" ? "抓取点|Grasp point" : "工具中心|SDK TCP";
  get("jointReadout").innerHTML = '<div>' + bi(point) + bi(ref) + '</div><div>XYZ<span>' + pos +
    ' cm</span></div><div>P · Y · R<span>' + pyr + '</span></div>';
}
function range(row, value, lo, hi, step) {
  const [r, num] = row.querySelectorAll("input");
  row.dataset.step = step;
  for (const el of [r, num]) {
    el.min = lo;
    el.max = hi;
    if (editing !== row && document.activeElement !== num) el.value = el === num ? fmt(value) : value;
  }
  r.style.setProperty("--fill", (100 * (r.value - lo)) / (hi - lo || 1) + "%");
  row.title = fmt(lo) + " … " + fmt(hi);
}
function showLimits(profile) {
  limitDraft = profile;
  const custom = profile === "custom";
  const [lo, hi, cap] = custom ? state.custom : state.limits;
  show("customBox", custom);
  show("saveBar", custom);
  get("couple").checked = cap !== null;
  get("cap").disabled = cap === null;
  get("cap").value = cap ?? state.custom[2] ?? 88.28;
  setBi(
    get("rule"),
    custom
      ? "仅用于离线仿真，可修改全部关节和腕部耦合|Simulation only · Edit all joint bounds and wrist coupling"
      : profile === "current"
        ? "腕部约束估算为 J6、J7 绝对值之和 ≤ 88.28°，待实机验证。|Estimated wrist limit · abs(J6) + abs(J7) ≤ 88.28°. Pending hardware verification."
        : "旧版腕部独立限位，无耦合|Independent legacy wrist limits",
  );
  get("limitRows").innerHTML = lo
    .map(
      (x, i) =>
        (i % 7 === 0
          ? section(["左臂|Left arm", "右臂|Right arm", "头部|Head"][i / 7], "min / max · °")
          : "") +
        '<div class="limit"><b>' +
        (i < 14 ? "J" : "H") +
        ((i % 7) + 1) +
        "</b>" +
        bi(joints[i < 14 ? i % 7 : i - 7]) +
        [x, hi[i]]
          .map(
            (value) =>
              '<input type="number" step="any" aria-label="角度 Angle" ' +
              (custom ? "" : "readonly") +
              ' value="' +
              fmt(value, custom ? 6 : 2) +
              '">',
          )
          .join("") +
        "</div>",
    )
    .join("");
  all("[data-key=profile]").forEach((b) => b.classList.toggle("active", b.dataset.val === profile));
  get("error").innerHTML = "";
}

const stages = {
  ...quality,
  A: "关节有解|Within limits",
  B: "终点无碰撞|Clear endpoints",
  C: "已找到路径|Paths found",
};
const scanNames = {
  waiting: "等待停手|Waiting",
  running: "扫描中|Scanning",
  paused: "已暂停|Paused",
  cancelled: "已取消|Cancelled",
  failed: "扫描失败|Scan failed",
  complete: "已完成|Complete",
};
const profileNames = { current: "2.8.7", legacy: "±43°", custom: "自定义 / Custom" };
function renderYaw(m) {
  const y = m.yawInfo;
  show("yawReadout", !!y);
  show("fixedTest", !m.yaw);
  if (!y) return;
  get("yawPose").textContent = (y.side === "left" ? "左臂" : "右臂") +
    " · P " + fmt(y.pitch) + "° · R " + fmt(y.roll) + "°";
  const numbers = raw("map", "numbers:");
  numbers.hidden = m.space !== "xy" || y.points > 300;
  const pt = y.selected;
  const el = get("yawDetail");
  if (!pt) {
    el.innerHTML = bi("点选色块或球体查看可用角度|Pick a tile or sphere to inspect Yaw");
    return;
  }
  const legend = {direct:"直连", via:"绕行", endpoint:"仅终点", pending:"待计算",
                  unknown:"路径未确定", miss:"未找到无碰撞终点"};
  const angles = pt.states.map((status, i) => {
    const a = -180 + y.step * i;
    const on = pt.angles.includes(a);
    const cls = on ? (m.yawMode === "end" ? "direct" : status) : status === "unknown" ? "uncertain" : "off";
    return '<span class="' + cls + '" title="' + legend[status] + '">' +
      (status === "pending" ? "…" : a + "°") + "</span>";
  });
  el.innerHTML = '<div class="line"><b>XYZ ' + pt.cm.map(v=>fmt(v,2)).join(" / ") +
    ' cm</b><strong>' + pt.angles.length + ' / ' + y.size + '</strong></div>' +
    '<div class="yawAngles">' + angles.join("") + '</div>' +
    '<div class="yawLegend">' +
    (m.yawMode === "end" ? '<b>终点通过</b>' :
      '<b>直连</b>' + (m.yawMode === "path" ? '<em>绕行</em>' : '') + '<i>未确定</i>') +
    (pt.axes === null ? "" : '<span>夹持轴 ' + pt.axes + ' / 12</span>') + '</div>' +
    '<small>只读选点 · 右侧目标不变 / Inspect only</small>';
}
function renderScan(m, hidden, side) {
  show("survey", !hidden);
  if (hidden) return;
  show("scanScope", !!side);
  if (side) {
    const scope = get("scanScope");
    scope.textContent = side === "left" ? "左臂扫描 · Left arm scan" : "右臂扫描 · Right arm scan";
    scope.title = "另一臂固定在起点，选点后规划双臂 · Other arm at start. Pick to plan both arms.";
  }
  const xyz = m.space === "xyz";
  const on = m.space !== "point" && m.state !== "off";
  show("progress", on);
  renderYaw(m);
  show("diffBar", on && !!m.difference);
  const toggle = get("survey").querySelector('[data-key="toggle"]');
  toggle.disabled = !on;
  if (!on) {
    get("scanPanel").hidden = true;
    get("survey").style.left = get("survey").style.top = get("survey").style.right = "";
  }
  toggle.classList.toggle("active", !get("scanPanel").hidden);
  for (const b of all('[data-key="map"]')) {
    const [cmd, val] = b.dataset.val.split(":");
    const active = cmd === "slice" ? m.slices.includes(+val) : val ? m[cmd] === val : m[cmd];
    b.classList.toggle("active", !!active);
    if (cmd === "lock") {
      b.innerHTML = icon(m.lock ? "lock" : "unlock");
      b.title = m.lock ? "解锁各轴 · Unlink axes" : "联动各轴 · Link axes";
      b.setAttribute("aria-label", b.title);
    }
    if (cmd === "compare")
      setBi(b, state.profile === "legacy" ? "对比新版|Compare current" : "对比实验|Compare trials");
    if (["box", "envelope"].includes(cmd)) b.hidden = !xyz;
    if (cmd === "control") {
      b.hidden =
        val === "pause"
          ? !["running", "waiting"].includes(m.state)
          : val === "resume"
            ? !["paused", "cancelled", "failed"].includes(m.state)
            : !["running", "paused", "waiting"].includes(m.state);
      if (val === "resume") setBi(b, m.state === "paused" ? "继续|Resume" : "重新扫描|Rescan");
    }
  }
  if (!on) return;
  for (const el of all("[data-field]")) {
    const { field, i } = el.dataset;
    el.parentElement.hidden = +i === 2 && !xyz;
    if (el !== document.activeElement) el.value = m[field === "step" ? "steps" : field][+i];
  }
  show("sliceOptions", xyz);
  get("samplePlane").textContent = m.sliceCm
    .map(([i, v]) => planeNames[i] + " · " + "XYZ"[i] + " = " + fmt(v) + " cm")
    .join(" / ");
  const done = m.yawInfo ? m.yawInfo.done : m.stats.reduce((sum, s) => sum + s.done, 0),
    total = m.total * (m.yawInfo ? m.yawInfo.size : m.stats.length);
  const percent = (100 * done) / total;
  const st = m.stats[0];
  const complete = m.state === "complete";
  const measuring = !!quality[m.layer];
  const message = complete
    ? m.yawInfo ? m.yawInfo.points + " / " + m.total : st[measuring ? "B" : m.layer] + " / " + total / m.stats.length
    : Math.round(percent) + "%";
  get("progress").innerHTML =
    "<i></i>" +
    bi(complete ? (m.yaw ? "有可用角度的点|Reachable points" : stages[m.layer]) : scanNames[m.state]) +
    "<b>" +
    (m.yaw ? "Yaw" : m.layer) +
    " · " +
    message +
    "</b>" +
    icon("down");
  get("survey").style.setProperty("--progress", percent + "%");
  let notes =
    m.layer === "C"
      ? "全图规划已开启，紫色为未确定|Full planning on · Purple is inconclusive"
      : m.layer === "B"
        ? "只检查终点，点选后规划|Endpoint check · Pick to plan"
        : "只检查关节限位|Joint limits only";
  if (m.paths && m.layer !== "C") notes = "后台已启用全图规划|Full planning enabled";
  drawReference(m);
  const d = m.difference;
  const comparison = d
    ? '<div class="mapKey">' +
      bi("共同 " + d.both + "|Both") +
      bi("仅当前 " + d.selected + "|Selected only") +
      bi("仅对照 " + d.reference + "|Reference only") +
      "</div>"
    : "";
  get("mapNote").innerHTML = measuring ? bi(qualityNote[m.layer]) : bi(notes);
  get("diffBar").innerHTML = comparison;
  for (const cmd of ["compare", "paths"]) raw("map", cmd + ":").disabled = measuring || m.yaw;
  show("heat", measuring);
  if (measuring) {
    const decimals = m.layer === "D" ? 5 : 2;
    get("heat").innerHTML = m.scale
      ? fmt(m.scale[0], decimals) +
        "<i></i>" +
        fmt(m.scale[1], decimals) +
        " " +
        units["DEFGH".indexOf(m.layer)]
      : "";
  }
  show("detour", m.paths && !!st.C2);
  if (st.C2) setBi(get("detour").querySelector("button"), "查看绕行点 · " + st.C2 + "|Show detour");
  get("progress").title = m.steps.slice(0, xyz ? 3 : 2).join(" × ") + " cm";
  get("progress").dataset.generation = m.serial;
  for (const k of ["opacity", "radius"]) {
    const input = get(k);
    if (!input.matches(":active")) input.value = m[k];
    input.style.setProperty("--fill", (100 * (m[k] - input.min)) / (input.max - input.min) + "%");
    input.nextElementSibling.textContent = m[k] + (k === "opacity" ? "%" : " mm");
    input.parentElement.hidden = k === "radius" && !xyz;
  }
  get("drawLimit").textContent = m.drawn < m.visible ? "显示 / Showing " + m.drawn + " / " + m.visible :
    m.yaw && !xyz && m.yawInfo.points > 300 ? "超过 300 个有效点，点选查看数量 · Pick for counts" : "";
  if (m.yaw) {
    get("stats").textContent = done + " / " + total + " 个姿态 · 缓存 " + m.hits + " · " +
      m.elapsed.toFixed(1) + " s";
    return;
  }
  get("stats").innerHTML =
    "<table><tr><th>组别 · Group</th><th>A</th><th>B</th><th>C</th><th>?</th></tr>" +
    m.stats
      .map(
        (v, i) =>
          "<tr><td>" +
          (m.compare ? (i ? "对照 Ref" : "当前 Sel") : profileNames[m.profiles[i]]) +
          "</td>" +
          [v.A, v.B, v.C, v.unknown].map((n) => "<td>" + (n ?? "—") + "</td>").join("") +
          "</tr>",
      )
      .join("") +
    "</table>" +
    bi(
      "已算 " +
        done +
        " / " +
        total +
        " · 缓存命中 " +
        m.hits +
        " · " +
        m.elapsed.toFixed(2) +
        " s|Evaluated · Cache hits · Time",
    ) +
    "<small>" +
    ({ curobo: "cuRobo · GPU", mixed: "混合计算 / Hybrid", fallback: "本地回退 / Local fallback" }[m.backend] || "本地 / Local") +
    " · — 未计算 / Not evaluated · ? 未确定 / Inconclusive</small>";
}
function curves(s, prev) {
  if (!s.chart) {
    get("curves").hidden = true;
    return;
  }
  if (get("curves").hidden) return;
  const graph = get("graph");
  const signature = [s.revision, s.chart.percent, s.chart.order, s.side].join("-");
  if (!prev?.chart || graph.dataset.path !== signature) {
    get("derivative").value = s.chart.order;
    const palette = ["#68dfc0", "#6aaeff", "#ffc169", "#f37c92", "#bc92fd", "#79cddb", "#b7cb71"];
    const { times, samples: full } = s.chart;
    const samples = s.dual ? full.slice(sideIndex() * 7, sideIndex() * 7 + 7) : full;
    const hi = Math.max(15, ...samples.flat()),
      lo = Math.min(-15, ...samples.flat());
    const y = (q) => 143 - (136 * (q - lo)) / (hi - lo);
    graph.dataset.path = signature;
    graph.innerHTML =
      [hi, 0, lo]
        .map(
          (q) =>
            '<text x="0" y="' +
            (y(q) + 4) +
            '">' +
            fmt(q, 0) +
            '</text><path class="grid" d="M36 ' +
            y(q) +
            'H500"/>',
        )
        .join("") +
      times.map((t) => '<path class="grid" d="M' + (36 + (464 * t) / s.duration) + ' 0V150"/>').join("") +
      samples
        .map(
          (v, i) =>
            '<polyline stroke="' +
            palette[i] +
            '" points="' +
            v.map((q, k) => 36 + (464 * k) / (v.length - 1) + "," + y(q)).join(" ") +
            '"/>',
        )
        .join("") +
      '<path id="cursor" d="M0 0V150"/>';
    get("curveLegend").innerHTML = palette
      .map((color, i) => '<span style="color:' + color + '">J' + (i + 1) + "</span>")
      .join("");
  }
  get("cursor").setAttribute("transform", "translate(" + (36 + (464 * s.time) / s.duration) + " 0)");
}
let armToken = null,
  dismissedToken = null;
const armDialog = get("armConfirm");
armDialog.addEventListener("close", () => {
  if (armToken) {
    dismissedToken = armToken;
    if (state.sources) send("isaac", ["cancelExit", armToken]);
    else send("robotPath", "cancel");
  }
  armToken = null;
});
function drawArm(s) {
  const m = s.robotPath;
  show("armControl", !!m && !s.dual && s.page === "workspace" && s.profile === "current");
  if (!m) return drawArmDialog(s.hardware?.mountReview);
  const go = raw("armPath", "send"),
    stop = raw("armPath", "stop");
  const held = m.controller === "ST_HOLDING" && s.link.connected;
  show("presetScene", m.tableFreePresets && !s.link.busy);
  raw("armPath", "cancel").hidden = m.phase !== "planning";
  go.hidden = s.link.busy || m.phase === "planning";
  show("quickRow", !!m.controller && !s.link.busy);
  for (const item of all("#quickRow button")) {
    item.disabled = item.dataset.val === "home" ? !m.home : !m.preset;
    item.title = !s.link.connected
      ? "先连接并同步 · Connect and sync first"
      : item.getAttribute("aria-label");
  }
  stop.hidden = m.phase !== "running" || m.method !== "ServoJ";
  go.disabled = s.link.connected ? !m.ready : connButton("connect").disabled;
  const action = s.link.connected ? "发送到真机|Send to Robot" : "连接并同步|Connect and sync";
  setBi(go, action);
  go.title = action.replace("|", " · ");
  go.setAttribute("aria-label", go.title);
  for (const el of all("header,main,#actions,#start,#workspace")) el.inert = m.phase === "running";
  let label = "";
  if (m.phase === "running" && m.method === "Home") label = "官方回位 · 等待空闲状态|Home · Waiting for idle";
  else if (m.phase === "running" && ["MoveJ","MoveP","MoveL"].includes(m.method)) label = m.method + " · 等待控制器完成|Waiting for " + m.method;
  else if (m.phase === "planning") label = "正在检查双臂路径|Checking both arms";
  else if (m.phase === "running")
    label =
      m.progress > 0
        ? "正在发送 " + Math.round(m.progress * 100) + "%|Streaming path"
        : "正在复核起点和路径|Checking start and path";
  else if (m.phase === "syncing") label = "等待真机停稳|Waiting for standstill";
  else if (s.link.connected && m.controller === "ST_IDLE")
    label =
      m.phase === "homed"
        ? "已回位并同步 · 当前空闲|Home synced · Idle"
        : "已空闲 · 轨迹执行需上层开发模式|Idle · Select High Level Dev for paths";
  else if (held) label = "已锁定 · 执行确认时将解除|ST_HOLDING · Release on confirmation";
  else if (s.link.connected && m.controller === "checking") label = "正在读取控制状态|Checking controller";
  else if (s.link.connected && m.controller === "mode") label = "请切换至上层开发模式|Select High Level Dev";
  else if (s.link.connected && m.controller && m.controller !== "ST_DEVED")
    label = "控制器尚未就绪|Controller not ready";
  else if (m.phase === "sent")
    label =
      "停点已同步 · 最大关节误差 " +
      m.residual.toFixed(2) +
      "°|Start synced · Peak joint error " +
      m.residual.toFixed(2) +
      "°";
  else if (s.link.connected && !m.ready)
    label = s.status === "planning" ? "正在规划|Planning path" : checkNames[s.diagnostics.preflight.status];
  const note = get("armStatus");
  note.hidden = !label && !m.error;
  note.classList.toggle("blocked", held || !!m.error);
  if (label) setBi(note, label);
  else note.textContent = "";
  if (m.error && !(held && m.error.includes("ST_HOLDING"))) {
    const detail = document.createElement("div");
    detail.textContent =
      {
        "Home accepted, idle state unconfirmed":
          "回位已受理，未确认空闲状态 · Home accepted, idle unconfirmed",
        "Operator stop": "已停止发送 · Stopped",
        "Already at pose": "已在该姿势 · Already at pose",
        "No clear path found": "没有找到无碰撞路径 · No clear path found",
      }[m.error] || "未完成 · Not completed — " + m.error;
    note.append(detail);
  }
  drawArmDialog(m.review);
}
function drawArmDialog(r) {
  if (!r && armDialog.open) armDialog.close();
  if (!r || armDialog.open || armToken === r.token || dismissedToken === r.token) return;
  armToken = r.token;
  const pair = r.side === "both";
  const titles = {
    prepare: "双臂待命|Prepare both arms",
    park: "双臂停车位|Park both arms",
    home: "官方回位|Home",
  };
  armDialog.querySelector("h2 .bi").outerHTML = bi(titles[r.action] || "发送到真机|Send to Robot");
  const confirm = raw("armPath", "confirm");
  const name = r.release ? "解除锁定并执行|Release and execute" : "确认执行|Confirm execution";
  setBi(confirm, name);
  confirm.setAttribute("aria-label", name.replace("|", " · "));
  confirm.title = confirm.getAttribute("aria-label");
  const rows =
    r.mountExit ? [
      ["手臂|Arm", bi(pair ? "双臂|Both arms" : r.side === "right" ? "右臂|Right arm" : "左臂|Left arm")],
      ["最大单轴转角|Max joint travel", r.maxDegrees.toFixed(1) + "°"],
      ["路径|Path", bi("远离机身至目标|Separate and reach target")],
    ] : r.action === "home"
      ? [
          ["执行方式|Action", bi("主控回位|Controller Home")],
          ["本地碰撞检查|Local collision check", bi("不执行|Skipped")],
          ["完成后|After motion", bi("进入空闲|Enter idle")],
        ]
      : pair
        ? [
            [
              "目标|Goal",
              bi(
                {
                  prepare: "原厂待命|OpenPI Prepare",

                  park: "左右 J3 ±85°|Park",
                }[r.action],
              ),
            ],
            [
              "左 / 右末端位移|Left / right displacement",
              r.distance.map((v) => v.toFixed(1)).join(" / ") + " cm",
            ],
            ["路径段数|Segments", r.segments],
          ]
        : [
            ["手臂|Arm", bi(r.side === "left" ? "左臂|Left arm" : "右臂|Right arm")],
            ["末端位移|End-effector displacement", r.distance.toFixed(1) + " cm"],
          ];
  if (r.method && r.action !== "home") rows.push(["控制方式|Command", r.method]);
  if (["MoveP","MoveL"].includes(r.method)) rows.push(["本地碰撞检查|Tron2 GUI collision check", bi("不执行|Skipped")]);
  if (pair && r.includeTable === false) rows.push(["环境|Scene", bi("无桌测试|No table")]);
  if (r.action !== "home")
    rows.push(["预计用时|Estimated duration", r.seconds.toFixed(1) + " s"], ["速度|Speed", r.percent + "%"]);
  get("armDetails").innerHTML = rows
    .map(([label, value]) => '<div class="line">' + bi(label) + "<b>" + value + "</b></div>")
    .join("");
  if (r.release)
    get("armDetails").innerHTML +=
      '<div class="releaseNote">' +
      bi(
        "双臂处于软急停。确认将解除锁定并执行本次动作。|Soft stop active. Confirm to release and run this move.",
      ) +
      "</div>";
  confirm.disabled = false;
  armDialog.showModal();
  raw("close", "armConfirm").focus();
}
function draw(s) {
  const prev = state;
  if (!prev && s.status === "joint_target") targetMode = "joints";
  s.io = s.hardware || s.isaac;
  state = s;
  drawSources(s,prev);
  if (s.io?.task) drawDojo(s.io, prev?.io);
  drawProgram(s.program);
  drawLink(s);
  drawArm(s);
  host.querySelector(".source").disabled = s.link.connected && s.page !== "teach";
  host.querySelector(".profile").disabled = s.link.connected;
  for (const e of all("#opening0 input,#opening0 button")) e.disabled = s.link.connected;
  if (s.link.message === "lost" && prev?.link?.message !== "lost") toast(gates.lost);
  if (s.link.message === "uncertain" && prev?.link?.message !== "uncertain") toast(gates.uncertain);
  const teach = s.page === "teach";
  show("workspace", !teach);
  drawArmEditor(s);
  const pickButton = raw("surface", "");
  show("closeViews", !teach && s.vision.cloudFrame != null);
  pickButton.disabled = !s.vision.depths.length || s.program.current >= 0 || !!s.io?.busy;
  pickButton.title = "点云或相机画面选点，只移动黄色目标 · Pick a surface from the cloud or camera · Target only";
  if (pickingSurface && (teach || pickButton.disabled || prev?.side !== s.side ||
      prev?.sources?.generation !== s.sources?.generation || prev?.vision.cloud !== s.vision.cloud)) armSurface(false);
  if (s.notice === "teachLimits") toast("超出示教范围，保留原始关节目标|Outside teaching range · Joint target retained");
  if (s.notice === "noSurface") toast("未命中有效深度，请重新选点|No valid depth · Pick again");
  if (s.notice === "surfaceSet") toast("抓取点已移到可见表面 · 朝向不变|Surface selected · Orientation unchanged");
  raw("align", "park").hidden = teach || s.dual || s.vision.inspect || s.program.current >= 0;
  raw("align", "park").disabled = !!s.io?.busy;
  show("modes", !teach);
  show("actions", !teach);
  if (prev?.page !== s.page) get("editorScroll").scrollTop = 0;
  for (const el of all("button[data-val]")) {
    const { key, val } = el.dataset;
    if (["dojo","table","switch","density","quality","surface","targetMode"].includes(key) || val === "sourceMenu" || val === "selfPoints") continue;
    const active = key === "layer" ? s.layers[val] : s[key] === val;
    if (key !== "profile" || !get("limits").open) el.classList.toggle("active", !!active);
  }
  renderScan(s.scan, s.status === "adjusting" || teach || s.vision.inspect || s.program.current >= 0,
    s.dual ? s.side : null);
  host.classList.toggle("replaying", s.program.current >= 0);
  curves(s, prev);
  const profile = host.querySelector(".profile"),
    source = host.querySelector(".source");
  profile.innerHTML = icon("tune") + bi(profiles[s.profile]) + icon("down");
  source.innerHTML = icon("robot") + bi(sources[s.source]) + icon("down");
  profile.title = profiles[s.profile].replace("|", " · ");
  profile.setAttribute("aria-label", profile.title);
  source.title = s.source === "feedback" ? "反馈起点 · Synced start" : "仿真起点 · Simulated start";
  source.setAttribute("aria-label", source.title);
  host.querySelector("[data-val=snapshot]").disabled = !s.snapshot;
  get("stamp").textContent = s.snapshot || "";
  setBi(
    get("estimate"),
    s.status === "joint_target" ? "目标角由 MoveJ 校验，直达前检查碰撞|MoveJ checks angles · Direct collision check" :
    s.profile === "current"
      ? "2.8.7 腕部耦合为估算值，待实机验证|Estimated wrist limits · Hardware unverified"
      : s.profile === "custom"
        ? "自定义限位仅用于仿真|Custom limits · Simulation only"
        : "旧版独立腕部限位|Legacy wrist limits",
  );
  const local = s.frame === "tool";
  get("frameNote").textContent = local ? "相对切换时的工具坐标 · Relative to tool at selection" : "";
  get("frameNote").hidden = !local;
  const spans = [
    [-100, 100],
    [-100, 100],
    s.frame === "table" ? [-50, 130] : [-100, 100],
    [-180, 180],
    [-180, 180],
    [-180, 180],
  ];
  s.pose.forEach((value, i) =>
    range(
      get("pose" + i),
      value,
      Math.min(...spans[i], value),
      Math.max(...spans[i], value),
      i < 3 ? 0.5 : 1,
    ),
  );
  range(get("offset0"), s.offset, Math.min(-100, s.offset), Math.max(150, s.offset), 1);
  range(get("opening0"), s.openings[sideIndex()], 0, 100, 1);
  const stalePath = s.status === "ok" && s.io?.status === "live" && !s.io.busy && !s.io.aligned;
  const good = !stalePath && ["preview", "ok", "clear", "joint_target"].includes(s.status);
  get("indicator").className = good ? "ok" : ["solving", "planning", "adjusting"].includes(s.status) ? "busy" : "warn";
  setBi(
    get("status"),
    s.io?.preset ? presetMessage(s.io) :
    jawOnDesk(s) ? "起点夹指贴桌|Jaw at tabletop" :
    s.io?.outsideLimits && s.status === "invalid_start" ? "超出规划范围|Outside planning range" :
    stalePath ? "路径起点已过期|Path start out of date" :
    s.mountExit ? "已规划远离机身路径|Separation path planned" :
    s.escape && s.kind === "C2" ? "先分离，再到目标|Separate, then approach" :
    s.escape ? "已找到分离路径|Separation path ready" :
    s.linearReady && s.status === "planning" ? "MoveP 求解中 · 直线已有解|MoveL ready · Select to preview" :
    s.linearReady && s.status === "no_ik" ? "MoveP 未找到解 · 直线已有解|MoveL ready · Select to preview" :
    s.linearReady ? "MoveP 未收敛 · 直线已有解|MoveL ready · Select to preview" :
    limxName(s) && s.status === "planning" ? "原厂规划中|LimX " + limxName(s) :
    limxName(s) && s.status === "ok" && s.poseError ?
      "终点偏差 " + s.poseError[0].toFixed(1) + " mm · " + s.poseError[1].toFixed(1) + "°|"
        + limxName(s) + " · Endpoint deviation" :
    limxName(s) && s.status === "no_ik" ? "原厂未找到逆解|" + limxName(s) + " · IK failed" :
    s.status === "preview"
      ? "无碰撞解 " + s.count + " / " + s.total + "|Collision-free IK solutions"
      : statusLabels[s.status] || statusLabels.failed,
  );
  setBi(get("jawNote"), limxName(s) ? "仅原厂规划 · Tron2 GUI 不检查碰撞|LimX only · No Tron2 GUI collision checks" :
    "夹指桌面容差 6 cm|Jaw overlap up to 6 cm");
  show("jawNote", !teach && targetMode === "pose" && (limxName(s) || s.sources?.current !== "robot" || s.sources.table.enabled));
  get("contact").textContent = s.contact;
  const collision = collisionLabel(s);
  if (collision) setBi(get("status"), collision);
  show("count", !teach && s.total && s.count !== s.total && s.status !== "preview");
  show("solutions", !!s.count);
  show("angles", !!s.arm);
  host.querySelector(".legend").hidden = teach;
  if (s.total) setBi(get("count"), s.count + " / " + s.total + " 组终点无碰撞|Collision-free IK solutions");
  get("index").textContent = s.pinned
    ? "指定关节 · Exact angles"
    : "逆解 · IK  " + (s.index + 1) + " / " + s.count;
  if (s.inspecting !== null) {
    get("index").textContent = "预览 · Preview #" + (s.inspecting + 1);
    setBi(get("status"), "终点预览|Endpoint preview");
  }
  if (s.arm)
    get("angles").innerHTML = s.arm
      .map((v, i) => "<span>J" + (i + 1) + "<b>" + fmt(v, 1) + "°</b></span>")
      .join("");
  drawLab(s);
  if (s.dual) {
    get("index").textContent = "双臂 · Pair " + (s.index + 1) + " / " + s.count;
    if (s.missing)
      setBi(get("status"), s.missing === "left" ? "左臂未找到解|No left IK" : "右臂未找到解|No right IK");
  }
  const exitButton = raw("align", "wristExit");
  const exitLabel = s.side === "right" ? "预览右臂分离|Preview right arm exit" : "预览左臂分离|Preview left arm exit";
  if (exitButton.dataset.label !== exitLabel) {
    exitButton.dataset.label = exitLabel;
    setBi(exitButton, exitLabel);
    exitButton.title = exitLabel.replace("|", " · ");
  }
  const bodyOverlap = s.mountExit || [s.contact, s.hardware?.error].some(
    x => x?.includes("base_Link") && /D405_|plate_/.test(x));
  exitButton.hidden = bodyOverlap || s.dual || s.vision.inspect || s.program.current >= 0 ||
    !(s.escape || s.hardware?.check === "collision" || s.status === "invalid_start" ||
      s.hardware?.error?.startsWith("Preset collision:"));
  exitButton.disabled = !!s.io?.busy;
  if (s.notice === "noWristExit") toast("此臂未找到分离路径，原目标已保留，可切换另一臂|No exit · Target kept · Try other arm");
  drawPlanButton(host.querySelector("[data-key=plan]"), s);
  if (s.notice === "longTrajectory") toast("轨迹超过 600 秒，无法导出|Export limit is 600 seconds");
  if (s.notice === "size")
    toast("采样点过多，请缩小范围或增大步长|Reduce bounds or increase spacing · 2.1M max");
  drawTiming(s);
  drawSimulation(s);
  show("summary", s.program.current < 0 && !s.vision.inspect && !s.simulation.run);
  if (s.notice === "projected") toast("已将仿真起点调整至新限位内|Simulated start adjusted to new limits");
  if (s.notice === "invalid") {
    const msg = "输入无效或超出限位|Invalid input or outside limits";
    if (get("limits").open) setBi(get("error"), msg);
    else toast(msg);
  }
  if (prev && get("limits").open && prev.profile !== s.profile && limitDraft !== "saving")
    showLimits(s.profile);
  if (get("limits").open && limitDraft === "saving") {
    if (s.notice === "invalid") limitDraft = "custom";
    else if (s.profile === "custom") get("limits").close();
  }
}
function edit(row, value, clamp = true) {
  let { input: key, index } = row.dataset;
  const r = row.querySelector("input");
  if (!Number.isFinite(value)) return;
  if (clamp && !(key === "goalJoint" && state.hardware?.jointReady !== undefined)) value = Math.min(+r.max, Math.max(+r.min, value));
  if (key === "opening") {
    key = "claw";
    index = sideIndex();
  }
  if (key === "goalJoint") {
    send(key,[state.side,+index,value]);
    return;
  }
  send(key, key === "offset" ? value : [+index, value]);
}
function bump(row, direction, fine) {
  const r = row.querySelector("input");
  edit(row, +r.value + direction * Number(row.dataset.step) * (fine ? 0.1 : 1));
}
const closePops = () => all(".popup").forEach((p) => (p.hidden = true));
host.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || !state) return;
  const { key, val, dir } = b.dataset;
  const opened = key === "pop" && !get(val).hidden;
  closePops();
  if (dir) {
    bump(b.closest(".row"), +dir, e.shiftKey);
    return;
  }
  switch (key) {
    case "targetMode":
      targetMode = val === "joints" ? "joints" : "pose";
      if (val !== "joints" && state.hasMoveP) {
        const method = val === "movep" || val === "movel" ? val : "studio";
        if (state.planner !== method) send("planner", method);
      }
      videoEditor.sync();
      drawArmEditor(state);
      get("editorScroll").scrollTop = 0;
      return;
    case "jointBase":
      send("goalJoint", [state.side, val, null]);
      return;
    case "surface":
      armSurface(!pickingSurface);
      return;
    case "quickPose":
      if (val === "home" ? state.robotPath.home : state.robotPath.preset) send("robotPath", ["preset", val]);
      return;
    case "armPath":
      if (val === "cancel") send("robotPath", "cancel");
      else if (val === "send") {
        if (!state.link.connected) send("link", "connect");
        else if (state.robotPath.ready) send("robotPath", ["review", [state.revision, state.chart.percent]]);
      } else if (val === "confirm" && get("armConfirm").open && armToken) {
        const token = (dismissedToken = armToken);
        armToken = null;
        b.disabled = true;
        if (state.sources) send("isaac", ["confirmExit", token]);
        else send("robotPath", ["confirm", token]);
        get("armConfirm").close();
      } else if (val === "stop") send("robotPath", "stop");
      return;
    case "switch":
      send("switch",val);
      return;
    case "table":
      if (val === "apply") {
        const fields = [0,1,2].map(i=>get("desk"+i));
        if (fields.every(f=>Number.isFinite(f.valueAsNumber))) send("table",fields.map(f=>f.valueAsNumber));
      } else send("table",val);
      return;
    case "dojo":
      send("isaac", [val === "reset" && state.io.status === "lost" ? "retry" : val, state.revision]);
      return;
    case "isaac":
      if (val === "run" && state.hardware && !state.io.busy) {
        if (ws.readyState !== 1) {
          toast("页面已断开，未发送|Disconnected · Not sent");
          return;
        }
        if (pendingRun) {
          toast("已点击，正在等待执行状态|Waiting for execution status");
          return;
        }
        toast("已点击，等待执行状态|Waiting for execution status");
        pendingRun = {error: state.io.error, timer: setTimeout(() => {
          pendingRun = null;
          toast("未收到执行状态，请核对真机与目标|No status received · Check robot and target");
        }, 1500)};
      }
      if (val === "run" && !state.io.busy && state.hardware && state.status === "joint_target") {
        send("isaac", ["moveJ", state.revision]);
      } else send("isaac", [val === "run" && state.io.busy ? "stop" : val, state.revision]);
      return;
    case "simulate":
      simulate(val);
      return;
    case "project":
      if (val === "load") get("projectFile").click();
      else send("project", "save");
      return;
    case "lab":
      get("quality").close();
      switchLab(val);
      return;
    case "create":
      send("obstacle", ["add", -1, val]);
      return;
    case "upload":
      get("modelFile").click();
      return;
    case "item":
      send("obstacle", ["select", +val]);
      return;
    case "floor":
      setFixture(true);
      return;
    case "fixture":
      if (val === "apply") setFixture(false);
      else send("obstacle", ["delete", state.fixtures.focus]);
      return;
    case "cam":
      send("vision", [val, null]);
      return;
    case "eye":
      send("vision", ["eye", val]);
      return;
    case "quality":
      send("vision", ["enhanced", val === "clean"]);
      return;
    case "density":
      send("vision", ["stride", Number(val)]);
      return;
    case "pinFeeds":
      pinned = !pinned;
      drawLab(state);
      videoEditor.sync();
      return;
    case "expand":
      if (!feedRail.hidden) {
        zoomFeed(zoom === val ? "" : val);
        return;
      }
      expanded = val;
      drawLab(state);
      videoEditor.sync();
      return;
    case "ref": {
      const values = [0, 1, 2, 3].map((i) => get("ref" + i).valueAsNumber);
      if (val === "apply" && !values.every((v) => Number.isFinite(v) && Math.abs(v) <= 1000)) {
        toast("请检查对照组数值|Check reference values");
        return;
      }
      send("scan", [
        "reference",
        val === "apply" ? [get("rSide").value, values.slice(0, 3), values[3], get("rProfile").value] : val,
      ]);
      refKey = "";
      return;
    }
    case "near":
      send("nearby", [state.revision, /^[0-9]+$/.test(val) ? +val : val]);
      return;
    case "anchor":
      anchor = anchor === null ? state.index : null;
      inspectRow(null);
      redrawScores(state);
      return;
    case "balance":
      orderBy = -1;
      redrawScores(state);
      return;
    case "scores":
      qualityRev = state.revision;
      scoresKey = "";
      get("quality").show();
      get("scanPanel").hidden = true;
      redrawScores(state);
      return;
    case "sort":
      orderDir = orderBy === +val ? -orderDir : [1, 2, 3].includes(+val) ? -1 : 1;
      orderBy = +val;
      redrawScores(state);
      return;
    case "ikrow":
      clearTimeout(hoverTimer);
      inspectRow(null);
      send("solution", +val);
      return;
    case "choose":
      send("pinIK", [state.revision, state.index]);
      get("quality").close();
      return;
    case "diagnostics":
    case "link":
      send(key, val);
      return;
    case "scale":
      trajectory("scale", +val);
      return;
    case "trajectory":
      trajectory(val);
      if (val === "preview") get("timing").hidden = true;
      return;
    case "page":
      if (lab) switchLab("");
      if (!get("program").hidden) drawer(false);
      send(key, val);
      return;
    case "drawer":
      if (lab) switchLab("");
      drawer(get("program").hidden);
      return;
    case "prog":
      editProgram(val);
      return;
    case "step":
      pick = +val;
      drawProgram(state.program);
      if (pick < state.program.clips.length) stepCmd("goto", pick);
      else if (state.program.current >= 0) stepCmd("stop");
      return;
    case "kindStep":
      kind = val;
      if (kind === "wait" || kind === "gripper") {
        get("param").max = kind === "wait" ? 600 : 100;
        get("param").min = kind === "wait" ? 0.1 : 0;
        get("param").step = kind === "wait" ? 0.1 : 1;
        get("param").value = kind === "wait" ? 1 : state.openings[sideIndex()];
      }
      drawProgram(state.program);
      return;
    case "map": {
      const [cmd, raw] = val.split(":");
      send("scan", [cmd, cmd === "slice" ? +raw : raw]);
      return;
    }
    case "align":
      if (val === "wristExit") targetMode = "pose";
      send(key, val);
      return;
    case "plan":
      send(state.status === "planning" ? "cancel" : "plan");
      return;
    case "toggle":
      if (val === "scanPanel") get("quality").close();
      get(val).hidden = !get(val).hidden;
      if (val === "curves") {
        get("timing").hidden = true;
        curves(state, null);
      }
      if (val === "timing") {
        get("curves").hidden = true;
        drawTiming(state);
      }
      if (val === "scanPanel") b.classList.toggle("active", !get(val).hidden);
      return;
    case "open":
      if (val === "limits") showLimits(state.profile);
      get(val).showModal();
      return;
    case "close":
      get(val).close();
      return;
    case "pop":
      show(val, !opened);
      return;
    case "summary":
      get("info").hidden = !get("info").hidden;
      return;
    case "theme":
      document.body.classList.toggle("paper");
      return;
    case "collapse":
      document.body.classList.toggle("folded");
      return;
    case "profile":
      if (val === "custom") showLimits(val);
      else {
        send(key, val);
        get("limits").close();
      }
      return;
    case "save": {
      const input = all(".limit input").map((n) => n.valueAsNumber);
      const cap = get("couple").checked ? get("cap").valueAsNumber : null;
      if (input.some((v) => !Number.isFinite(v)) || (cap !== null && !Number.isFinite(cap))) {
        setBi(get("error"), "请填写完整角度|Enter all angles");
        return;
      }
      limitDraft = "saving";
      send("custom", [input.filter((_, i) => !(i % 2)), input.filter((_, i) => i % 2), cap]);
      return;
    }
    case "cycle":
      send("solution", (state.index + Number(val) + state.count) % state.count);
      return;
    default:
      send(key, val);
  }
});
host.addEventListener("input", (e) => {
  const row = e.target.closest(".row");
  if (["opacity", "radius"].includes(e.target.id)) send("scan", [e.target.id, +e.target.value]);
  if (e.target === get("couple")) get("cap").disabled = !e.target.checked;
  if (!row || e.target.type !== "range") return;
  editing = row;
  row.querySelector("input[type=number]").value = fmt(+e.target.value);
  e.target.style.setProperty(
    "--fill",
    (100 * (+e.target.value - e.target.min)) / (+e.target.max - e.target.min) + "%",
  );
  edit(row, +e.target.value);
});
// Drag the status row away from samples without moving the 3D camera.
let floating = null,
  moved = false;
const panel = get("survey");
function pin(x, y) {
  const rect = panel.parentElement.getBoundingClientRect();
  panel.style.left = Math.max(4, Math.min(x - rect.left, rect.width - panel.offsetWidth - 4)) + "px";
  panel.style.top = Math.max(4, Math.min(y - rect.top, rect.height - panel.offsetHeight - 4)) + "px";
  panel.style.right = "auto";
}
get("progress").addEventListener("pointerdown", (e) => {
  const rect = panel.getBoundingClientRect();
  floating = [e.clientX - rect.left, e.clientY - rect.top, e.clientX, e.clientY];
  moved = false;
  e.currentTarget.setPointerCapture(e.pointerId);
});
get("progress").addEventListener("pointermove", (e) => {
  if (!floating) return;
  if (!moved && Math.hypot(e.clientX - floating[2], e.clientY - floating[3]) < 4) return;
  moved = true;
  pin(e.clientX - floating[0], e.clientY - floating[1]);
});
get("progress").addEventListener("lostpointercapture", () => {
  floating = null;
});
get("progress").addEventListener("click", (e) => {
  if (moved) e.stopPropagation();
  moved = false;
});
const scanObserver = new ResizeObserver(() => {
  if (panel.style.left && !panel.hidden) {
    const r = panel.getBoundingClientRect();
    pin(r.x, r.y);
  }
});
scanObserver.observe(panel);
lifecycle.signal.addEventListener("abort", () => scanObserver.disconnect());
window.addEventListener(
  "resize",
  () => {
    panel.style.left = panel.style.right = panel.style.top = "";
  },
  { signal: lifecycle.signal },
);
get("graph").addEventListener("click", (e) => {
  const rect = get("graph").getBoundingClientRect();
  send("seek", Math.max(0, Math.min(1, (((e.clientX - rect.left) / rect.width) * 500 - 36) / 464)));
});
host.addEventListener("focusin", e => {
  if (state?.hardware && e.target.matches('#armEditor input[type="number"]')) {
    const index = +e.target.closest(".row").dataset.index;
    e.target.value = fmt(state.armGoal.degrees[index], 8);
    e.target.select();
  }
});
host.addEventListener("change", (e) => {
  const { field, i } = e.target.dataset;
  if (field) {
    const v = e.target.valueAsNumber;
    if (field === "step") send("scan", ["step", [+i, v]]);
    else send("scan", ["region", ["low", "high"].map((k) => [0, 1, 2].map((j) => get(k + j).valueAsNumber))]);
    e.target.blur();
    return;
  }
  const row = e.target.closest(".row");
  if (!row) return;
  editing = null;
  if (e.target.type === "number") {
    edit(row, e.target.valueAsNumber, !["pose", "offset"].includes(row.dataset.input));
    e.target.blur();
  } else edit(row, +e.target.value);
});
host.addEventListener(
  "wheel",
  (e) => {
    const row = e.target.closest(".row");
    if (row && e.target.tagName === "INPUT") {
      e.preventDefault();
      bump(row, -Math.sign(e.deltaY), e.shiftKey);
    }
  },
  { passive: false },
);
document.addEventListener(
  "pointerdown",
  (e) => {
    if (!e.target.closest(".popup,[data-key=pop]")) closePops();
    if (!host.contains(e.target) && document.activeElement?.tagName === "INPUT")
      document.activeElement.blur();
  },
  { capture: true, signal: lifecycle.signal },
);
document.addEventListener(
  "keydown",
  (e) => {
    if (videoEditor.shortcut(e)) { e.preventDefault(); e.stopImmediatePropagation(); return; }
    if (e.key === "Escape" && pickingSurface) {
      armSurface(false);
      e.stopImmediatePropagation();
      return;
    }
    if (e.key === "Escape" && get("dojoMenu") && !get("dojoMenu").hidden) {
      closePops();
      get("dojoTask").focus();
      e.stopImmediatePropagation();
      return;
    }
    if (e.key === "Escape" && state?.simulation.active) {
      simulate("stop");
      e.stopImmediatePropagation();
      return;
    }
    if (zoom && e.key === "Escape" && !host.querySelector("dialog:modal")) {
      zoomFeed("");
      e.stopImmediatePropagation();
      return;
    }
    if (get("quality").open && e.key === "Escape") {
      get("quality").close();
      e.stopImmediatePropagation();
      return;
    }
    if (["INPUT", "SELECT"].includes(e.target.tagName) || host.querySelector("dialog:modal")) {
      if (e.key === "Enter" && e.target.tagName === "INPUT") e.target.blur();
      if (e.key === "Escape" && e.target.tagName === "INPUT") {
        if (e.target.closest(".row"))
          e.target.value = fmt(Number(e.target.closest(".row").querySelector("input").value));
        e.target.blur();
      }
      e.stopImmediatePropagation();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    const mode = { KeyG: "move", KeyR: "rotate", KeyT: "all" }[e.code];
    if (mode) send("mode", mode);
    if (e.code === "KeyP") {
      if (!get("program").hidden) stepCmd("play");
      else send("play");
    }
    if (e.code === "KeyF") send("view", "focus");
    if (e.code === "Escape") {
      closePops();
      if (!get("scanPanel").hidden) get("scanPanel").hidden = true;
      else if (!get("timing").hidden) get("timing").hidden = true;
      else if (!get("curves").hidden) get("curves").hidden = true;
      else send("cancel");
    }
  },
  { capture: true, signal: lifecycle.signal },
);
/* CAMERA_EDIT */
ws.binaryType = "arraybuffer";
ws.onmessage = (event) => {
  if (event.data instanceof ArrayBuffer) return videoEditor.volume(event.data);
  const msg = JSON.parse(event.data);
  if (msg.overlay) return videoEditor.geometry(msg.overlay);
  if (msg.images) {
    if (state?.io && msg.telemetry) {
      state.vision = msg.telemetry;
      Object.assign(state.io, msg.rates);
      if (msg.feedback && state.io.status === "live") {
        state.io.feedback = msg.feedback;
        state.io.clawTargets = msg.clawTargets;
        showFeedback(msg.feedback, msg.clawTargets);
      }
      drawIsaac(state.io);
      if (lab === "camera") {
        const v = state.vision;
        cloudStats(v);
        get("captureStatus").textContent = (state.hardware ? "实时真机 · Live robot · " : "实时仿真 · Live simulation · ") + new Date(Number(v.stamp)).toLocaleTimeString() + (state.sources?.cameraError ? " · " + state.sources.cameraError : "");
      }
    }
    imagePacket(msg);
  }
  else { draw(msg); videoEditor.sync(); }
};
ws.onclose = () => {
  armDialog.close();
  show("armControl", false);
  get(state?.sources ? "connection" : "offline").innerHTML = bi("已断开，请刷新|Disconnected · Reload");
  feedRail.hidden = true;
  videoEditor.sync();
  host.classList.add("lost");
};
