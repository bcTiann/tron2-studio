// Exercise the Studio camera controls without a renderer or a robot.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../src/tron2_pose_studio/station/studio.js"), "utf8");
const guard = source.slice(source.indexOf("function guardCameraKeys("), source.indexOf("const stopCameraKeys ="));

function camera() {
  const window = new EventTarget(), document = new EventTarget();
  let frame, timer, distance = 0;
  window.__viserMutable = {cameraControl:{enabled:true, forward(step) { distance += step; }}};
  const scope = {
    window, document, host:{querySelector:()=>null}, performance:{now:()=>5000},
    requestAnimationFrame(fn) { frame=fn; return 1; },
    cancelAnimationFrame() { frame=null; },
    setTimeout(fn) { timer=fn; return 1; },
    clearTimeout() { timer=null; },
  };
  vm.runInNewContext(guard, scope);
  scope.guardCameraKeys(new AbortController().signal);
  const send = (name, fields) => window.dispatchEvent(Object.assign(new Event(name), fields));
  send("keydown", {code:"KeyW"});
  return {send, move:t=>frame?.(t), expire:()=>timer?.(), distance:()=>distance};
}

test("idle time does not amplify a tap or a stalled animation frame", () => {
  const c = camera();
  assert(Math.abs(c.distance()-0.01)<1e-6);
  c.move(5100);
  assert(c.distance()<=0.041);
  const before = c.distance();
  c.move(6500);
  assert.equal(c.distance(),before);
});

for (const reason of ["timeout","blur","pagehide","pointercancel","keyup","Escape","Meta"]) {
  test(reason+" stops movement and ignores stale repeats", () => {
    const c = camera();
    const before = c.distance();
    if (reason==="timeout") c.expire();
    else if (reason==="Meta" || reason==="Escape") c.send("keydown",{key:reason,metaKey:reason==="Meta"});
    else c.send(reason,{code:"KeyW"});
    c.send("keydown",{code:"KeyW",repeat:true});
    c.move(5020);
    assert.equal(c.distance(),before);
  });
}
