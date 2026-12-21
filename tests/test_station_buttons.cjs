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
