// Run with node --test tests/test_station_buttons.cjs. No device or network access.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../src/tron2_pose_studio/station/studio.js"), "utf8");
const scope = {};
for (const [start, end] of [
  ["const bi =", "const button ="],
  ["const setBi =", "const toast ="],
  ["function drawRunButton(", "let pendingRun"],
]) vm.runInNewContext(source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start))), scope);

for (const direct of [false, true]) {
  test((direct ? "MoveJ" : "Path") + " retains the click target across feedback updates", () => {
    let writes = 0;
    const run = {
      dataset: {}, matches: () => true, setAttribute() {},
      set innerHTML(html) { writes++; },
    };
    const a = {real: true, status: "live", available: !direct, jointReady: direct};
    const render = () => scope.drawRunButton(run, {}, a, direct, false, false);
    for (let i = 0; i < 100; i++) render();
    assert.equal(writes, 1);
    assert.equal(run.disabled, false);
    assert.match(run.title, direct ? /MoveJ/ : /Run path/);
    a.busy = true;
    a.canStop = !direct;
    render();
    assert.equal(run.disabled, direct);
    assert.match(run.title, direct ? /Executing/ : /Stop stream/);
    a.busy = false;
    render();
    assert.equal(run.disabled, false);
    assert.equal(writes, 3);
  });
}

test("the rejection displays the controller values verbatim", () => {
  const error = "MoveJ rejected by controller: target wrist state is outside coupled limits for right_arm (code=8, actual=1.58169, limit=1.5408)";
  assert.match(scope.motionFailure(error), /右腕.*1\.58169 > 1\.5408/);
  assert.equal(scope.motionFailure("Disconnected"), "Disconnected");
});

test("workspace grippers send one command on their own channel", () => {
  const calls = [];
  const controls = {
    state: {io: {canAdjust: true, ranges: [[-45,-90,0,0],[45,90,100,100]]}},
    get: id => ({valueAsNumber: {jawSpeed2: 25, jawSpeed3: 64, jawForce2: 50, jawForce3: 21}[id]}),
    axesQuick: Array.from({length:4}, () => ({min:0,max:100,style:{setProperty(){}}})),
    send: (key,data) => calls.push([key, JSON.stringify(data)]),
    axisDock: {addEventListener(name, fn) {assert.equal(name,"click"); this.click = fn;}},
    clearTimeout,
  };
  vm.runInNewContext(source.slice(source.indexOf("let queuedAxes"),source.indexOf("function drawQuick(")) +
    source.slice(source.indexOf('axisDock.addEventListener("click"'),source.indexOf('lifecycle.signal.addEventListener("abort", () => clearTimeout(sendTimer))')),controls);
  function press(aux, value) {
    controls.axisDock.click({target: {closest: () => ({dataset: {aux,value}})}, stopPropagation() {}});
  }
  press("2","0");
  press("3","100");
  controls.state.io.canAdjust = false;
  press("2","100");
  assert.deepEqual(calls, [["quickControl",'{"2":{"opening":0,"speed":25,"force":50}}'],["quickControl",'{"3":{"opening":100,"speed":64,"force":21}}']]);
});

test("desk recovery hint is specific to a jaw already against the table", () => {
  const contact = "desk / grasper_L_jaw_left_Link";
  assert.equal(scope.jawOnDesk({status:"invalid_start", contact}), true);
  assert.equal(scope.jawOnDesk({status:"endpoint_collision", contact}), false);
  assert.equal(scope.jawOnDesk({status:"invalid_start", contact:"desk_jaw_limit / grasper_L_jaw_left_Link"}), false);
  assert.equal(scope.jawOnDesk({status:"invalid_start", contact:"desk / wrist_roll_R_Link"}), false);
});

test("workspace replaces the timeline and Teach with the planned duration beside Run", () => {
  assert.doesNotMatch(source, /"timeline"|"seek" id=|id="teach"|button[(]"page", "teach"|button[(]"adopt"/);
  assert.match(source, /id="executeRow".*id="pathTime".*button[(]"isaac", "run"/);
  assert.match(source, /"goalJoint"/);
  const time = {dataset: {}, matches: () => false, setAttribute() {}};
  const run = {};
  const container = () => ({insertBefore(el, next) {el.parentElement = this; el.next = next;}});
  const nodes = {pathTime: time, program: {hidden: true}, timing: {hidden: true},
    curves: {hidden: true}, actions: container(), executeRow: container()};
  const context = {get: id => nodes[id], raw: () => run};
  for (const [start, end] of [["const bi =", "const button ="], ["const setBi =", "const toast ="],
      ["function drawTiming(", "let lab ="]]) {
    vm.runInNewContext(source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start))), context);
  }
  const plan = {kind: "C1", chart: {mode: "direct"}, io: {}, inspecting: null, vision: {},
    program: {current: -1}, simulation: {}, duration: 2.35, time: 0.8};
  context.drawTiming(plan);
  assert.equal(time.hidden, false);
  assert.equal(time.parentElement, nodes.executeRow);
  assert.equal(time.next, run);
  assert.match(time.innerHTML, /2[.]35 s/);
  context.drawTiming({...plan, io: null, duration: 4.7});
  assert.equal(time.parentElement, nodes.actions);
  assert.match(time.innerHTML, /4[.]7 s/);
  for (const change of [{kind: null}, {chart: null}, {status: "joint_target"}, {duration: 0},
                        {program: {current: 0}}, {simulation: {active: true}}]) {
    nodes.timing.hidden = false;
    context.drawTiming({...plan, ...change});
    assert.ok(time.hidden && nodes.timing.hidden);
  }
});

test("a single-arm IK result permits manual planning after invalid_start", () => {
  vm.runInNewContext(source.slice(source.indexOf("function drawPlanButton("),
    source.indexOf("function drawRunButton(")), scope);
  const button = {dataset: {}, matches: () => false};
  const s = {status: "invalid_start", count: 20, scheduled: false, dual: false};
  scope.drawPlanButton(button, s);
  assert.equal(button.hidden, false);
  assert.equal(button.disabled, false);
  assert.match(button.innerHTML, /Plan to target/);
  scope.drawPlanButton(button, {...s, dual:true, contact:"D405_R / base_Link"});
  assert.equal(button.hidden, false);
  assert.equal(button.disabled, false);
  for (const change of [{scheduled: true}, {dual: true}, {count: 0}, {status: "ok"}]) {
    scope.drawPlanButton(button, {...s, ...change});
    assert.ok(button.hidden);
  }
  assert.doesNotMatch(source, /raw[(]"choose", ""[)].disabled = !entries.length [|][|] s.status === "invalid_start" [|][|]/);
});

test("body separation confirmation shows selected travel for a single arm and pair", () => {
  for (const side of ["right", "both"]) {
    const details = {};
    const dialog = {querySelector: () => ({}), showModal() { this.open = true; }};
    const btn = {matches: () => false, setAttribute() {}, getAttribute() {}, focus() {}};
    const ctx = {get: () => details, armDialog: dialog, raw: () => btn,
      armToken: null, dismissedToken: null};
    vm.runInNewContext(source.slice(source.indexOf("const bi ="), source.indexOf("const button =")) +
      source.slice(source.indexOf("const setBi ="), source.indexOf("const toast =")) +
      source.slice(source.indexOf("function drawArmDialog("), source.indexOf("function draw(s)")), ctx);
    ctx.drawArmDialog({mountExit:true, side, method:"ServoJ", token:"test", maxDegrees:15.3, seconds:2, percent:50});
    assert.equal(dialog.open, true);
    assert.match(details.innerHTML, /15.3°/);
    assert.match(details.innerHTML, /ServoJ/);
    assert.match(details.innerHTML, side === "both" ? /Both arms/ : /Right arm/);
    assert.match(btn.innerHTML, /Confirm execution/);
  }
});
