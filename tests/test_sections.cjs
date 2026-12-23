const {test}=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const context={self:{},TextDecoder};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,"../src/tron2_pose_studio/station/section_worker.js"),"utf8"),context);
test("total thickness and orthogonal views use the same unmodified cloud",()=>{
  // Signed tenths of a millimetre in Base, including points near both borders.
  const data=new Int16Array([30,6,30,10000, 30,-9,10,2900, 30,11,20,9000, 4,40,5,9900]);
  const cut=(width,yaw=0)=>context.cut(data,[0,0,0],yaw,width);
  assert.equal(cut(1)[0].length,0);
  assert.equal(cut(2)[0].length,6);
  assert.equal(cut(2)[1].length,3);
  assert.equal(cut(2,Math.PI/2)[0].length,3);
  assert.equal(cut(10)[0].length,12);
  assert(Math.abs(cut(2)[0][5]-.29)<1e-5);
});

const editor=fs.readFileSync(path.join(__dirname,"../src/tron2_pose_studio/station/camera_edit.js"),"utf8");
vm.runInNewContext(editor.slice(editor.indexOf("function profileView("),editor.indexOf("function scatter(")),context);
test("1x keeps the tool and table visible without stretching either axis",()=>{
  for(const [w,h] of [[401,218],[290,320],[701,135]]){
    for(const z of [-.04,0,.04,.20,.45]){
      const {cx,cy,scale}=context.profileView(w,h,z,1);
      assert.equal(cx,w/2);
      assert(cy>=.095*scale && cy+.063*scale<h);
      assert(cy+z*scale>0 && cy+(z+.01)*scale<h);
      assert(cx-.13*scale>0 && cx+.13*scale<w);
      assert.equal(context.profileView(w,h,z,2).scale,scale*2);
    }
  }
});
test("20 cm vertical grasp shows a bowl in one cut and table in both",()=>{
  const z=.2, desk=-.48;
  const {cy,scale}=context.profileView(401,218,z,1);
  const points=new Int16Array([4000,4000,-4800,10000, 4280,3359,-4290,10000]);
  const [along,across]=context.cut(points,[.4,.4,desk+z],113.6*Math.PI/180,6);
  assert.equal(along.length,6);
  assert.equal(across.length,3);
  for(const row of [along,across]){
    for(let i=1;i<row.length;i+=3){
      const y=cy+(desk+z-row[i])*scale;
      assert(y>cy && y<218);
    }
  }
});

test("projection includes off-slice surfaces, rejects old frames and preserves both orthogonal axes",()=>{
  const q=new Int16Array([450,700,400,10000, 510,620,520,-9400]);
  assert.equal(context.cut(q,[0,0,0],0,6)[0].length,0);
  const [front,side]=context.project(q,[0,0,.1],0,0,false);
  const alpha=(plane,u,v)=>plane.pixels[4*((plane.hi-v)*plane.w+190+u)+3];
  assert(alpha(front,45,40)>0);
  assert(alpha(side,70,40)>0);
  assert.equal(front.count,1);
  const [plan]=context.project(q,[0,0,.1],Math.PI/2,0,true);
  assert(alpha(plan,70,-45)>0);
  assert.equal(plan.count,1);
  const old=context.cut(q,[.051,.062,0],0,2)[0];
  assert(Math.abs(old[2]-.94)<1e-5);
});
test("switching to the measured gripper recuts a frozen frame without moving the target",()=>{
  const meta={count:2,depth:{},jaws:{},serial:14,hand:{
    side:"right",point:[.5,.2,.1],rotation:[[0,-1,0],[0,0,1],[-1,0,0]]
  }};
  const header=JSON.stringify(meta);
  const size=Math.ceil(header.length/4)*4;
  const packet=new ArrayBuffer(4+size+16);
  new DataView(packet).setUint32(0,size,true);
  new Uint8Array(packet,4,size).set(Buffer.from(header.padEnd(size)));
  new Int16Array(packet,4+size).set([0,0,100,9500,5000,2000,400,9400]);
  const data={packet,mode:"slice",side:"right",thickness:6,center:[0,0,0],yaw:0,table:0};
  let output;
  context.self.postMessage=r=>{output=r};
  context.self.onmessage({data});
  assert.equal(output.rows[0].length,3);
  assert(Math.abs(output.rows[0][1]-.01)<1e-5);
  context.self.onmessage({data:{...data,packet:null,follow:true}});
  assert(Math.abs(output.rows[0][1]-.04)<1e-5);
  assert.equal(output.pose.yaw,Math.PI/2);
  context.self.onmessage({data:{...data,packet:null,follow:true,side:"left"}});
  assert(!output.pose);
  assert.deepEqual(data.center,[0,0,0]);
});

test("overhead keeps head right and forward fixed across gripper rotations and pivots",()=>{
  const ui={
    mode:()=>"top",profileDrag:null,pref:{mm:2},state:{goal:[0,0,0,90,-180,0]},
    column:(r,i)=>r.map(row=>row[i])
  };
  vm.runInNewContext(editor.slice(editor.indexOf("function headRightYaw("),editor.indexOf("function requestCut(")),ui);
  const target={point:[0,0,.2],rotation:[[0,0,-1],[0,-1,0],[-1,0,0]]};
  const hand={side:"left",point:[0,0,.1],rotation:[[0,-1,0],[1,0,0],[0,0,1]]};
  const header=JSON.stringify({count:2,serial:1,depth:{},hand});
  const size=Math.ceil(header.length/4)*4;
  const packet=new ArrayBuffer(4+size+16);
  new DataView(packet).setUint32(0,size,true);
  new Uint8Array(packet,4,size).set(Buffer.from(header.padEnd(size)));
  // One surface forward and left, one closer and right.
  new Int16Array(packet,4+size).set([500,300,500,9900,-200,-600,500,9900]);
  let output;
  context.self.postMessage=r=>{output=r};
  function project(follow,frame=null){
    context.self.onmessage({data:{...ui.cutPose(target),mode:"top",side:"left",follow,table:0,packet:frame}});
    const plane=output.planes[0];
    assert.equal(plane.count,2);
    return plane.pixels;
  }
  const visible=(pixels,x,y)=>pixels[4*((190+y)*380+190+x)+3]>0;
  const original=project(false,packet);
  assert(visible(original,-30,-50) && visible(original,60,20));
  ui.state.goal[4]=90;
  assert.deepEqual(project(false),original);
  target.rotation=hand.rotation;
  assert.deepEqual(project(false),original);
  assert.deepEqual(project(true),original);
  assert.equal(output.pose.center[2],hand.point[2]);
  // A turned head now sees base +X to the right, +Y above.
  vm.runInNewContext("topYaw=headRightYaw([1,0,0,0,0],topYaw)",ui);
  const turned=project(true);
  assert(visible(turned,50,-30) && visible(turned,-20,60));
  assert.deepEqual(project(false),turned);
  assert.equal(ui.headRightYaw(null,.42),.42);
  assert.equal(ui.headRightYaw([0,0,0,0,0],.42),.42);
  ui.mode=()=>"ortho";
  assert.equal(ui.cutPose(target).yaw,Math.PI/2);
});

test("profile drags invert the visible axes with no displacement into the screen",()=>{
  const ui={};
  vm.runInNewContext(editor.slice(editor.indexOf("function profileMove("),editor.indexOf("function cancelProfile(")),ui);
  for(const top of [true,false]){
    for(const angle of [0,.72,Math.PI/2,-Math.PI/2,-Math.PI]){
      const u=Math.cos(angle),v=Math.sin(angle);
      for(const scale of [500,1500,3000]){
        const view={top,u,v,scale};
        const drag=lock=>ui.profileMove(view,.032*scale,-.018*scale,lock);
        const [x,y,z]=drag(false).delta;
        assert(Math.abs(x*u+y*v-.032)<1e-10);
        assert(Math.abs(y*u-x*v-(top?.018:0))<1e-10);
        assert.equal(z,top?0:.018);
        assert.equal(drag(true).up,0);
        assert.equal(ui.profileMove(view,1,-4,true).right,0);
        assert.equal(ui.profileMove(view,0,scale*.01,false).up,-10);
      }
    }
  }
});

test("the projected yellow handle edits the target, with one commit per drag",()=>{
  const plot={style:{},getBoundingClientRect:()=>({left:30,top:15}),setPointerCapture(){},hasPointerCapture(){return false}};
  const target={tcp:[0,.2,.2],point:[.04,.2,.2]};
  const view={handle:[170,85],scale:1000,u:0,v:-1,mode:"top",top:true,follow:true,revision:3};
  const actions=[];
  const ui={slices:[{canvas:plot,view}],state:{cameraEdit:target,side:"right",revision:3},
    add:(a,b)=>a.map((v,i)=>v+b[i]),action:(key,args)=>actions.push([key,args]),
    mode:()=>"top",following:()=>true,editing:()=>true,profileDrag:null,drag:null,
    timer:0,clearTimeout(){},setTimeout(){},pending:false,ghost:null,queue(){}};
  vm.runInNewContext(editor.slice(editor.indexOf("function profileMove("),editor.indexOf("const note=el(")),ui);
  const event={offsetX:170,offsetY:85,clientX:200,clientY:100,button:0,pointerId:1,preventDefault(){}};
  const end={...event,clientX:225,clientY:90};
  plot.onpointerdown({...event,clientX:120});
  assert.equal(ui.profileDrag,null);
  plot.onpointerdown(event);
  plot.onpointermove(end);
  assert.equal(actions.length,0);
  assert(Math.abs(ui.ghost.point[1]-.175)<1e-10);
  assert(Math.abs(ui.ghost.tcp[0]-.01)<1e-10);
  plot.onpointercancel(end);
  plot.onpointerup(end);
  assert.equal(actions.length,0);
  plot.onpointerdown(event);
  plot.onpointerup(event);
  assert.equal(actions.length,0);
  plot.onpointerdown(event);
  plot.onpointerup(end);
  assert.equal(actions.length,1);
  assert.equal(actions[0][0],"sample");
  assert(Math.abs(actions[0][1][0]-.05)<1e-10);
  assert.equal(actions[0][1][2],.2);
  assert.deepEqual(target.point,[.04,.2,.2]);
});

test("camera selection and top ceiling precede occlusion, including on a frozen packet",()=>{
  const header=JSON.stringify({count:3,depth:{},words:7,serial:42});
  const size=Math.ceil(header.length/4)*4;
  const packet=new ArrayBuffer(4+size+42);
  new DataView(packet).setUint32(0,size,true);
  new Uint8Array(packet,4,size).set(Buffer.from(header.padEnd(size)));
  new Int16Array(packet,4+size).set([
    0,0,-3100,9000,0xffff,0xff,1,   // head: white arm
    0,0,-4780,9000,0x09e0,0x183,2,  // left: low red object
    0,0,-4800,9000,0x4180,0x210,3   // right: brown table
  ]);
  let output;
  context.self.postMessage=r=>{output=r};
  const run=opts=>{
    context.self.onmessage({data:{center:[0,0,-.4],yaw:0,table:-.48,mode:"top",rgb:true,...opts}});
    return output;
  };
  function center(o){
    const p=o.planes[0],i=4*(190*p.w+190);
    return Array.from(p.pixels.slice(i,i+4));
  }
  assert.deepEqual(center(run({packet})),[255,255,255,245]);
  assert.deepEqual(center(run({maxCm:5})),[224,9,131,245]);
  assert.deepEqual(center(run({eyes:2})),[224,9,131,245]);
  assert.deepEqual(center(run({eyes:6,maxCm:0})),[128,65,16,245]);
  assert.equal(run({eyes:0}).planes[0].count,0);
  assert.equal(run({eyes:3,maxCm:0,mode:"ortho"}).planes[0].count,2);
  const cut=run({eyes:2,maxCm:0,mode:"slice",thickness:2});
  assert.equal(cut.rowStride,4);
  for(const row of cut.rows){
    assert.equal(row.length,4);
    assert.equal(row[3],0xe00983);
  }
  assert.notDeepEqual(center(run({eyes:2,rgb:false})),[224,9,131,245]);
});

test("overhead keeps distant corners and clips to a movable rectangle, not a radius",()=>{
  const points=new Int16Array([7000,4300,1500,9900, -7000,-4300,1800,9500, 6000,0,500,-9900]);
  const viewport={center:[0,0],w:1600,h:1000,pitch:1};
  const [full]=context.project(points,[.8,-.7,.2],0,0,true,{viewport});
  assert.equal(full.count,2);
  assert(full.pixels[4*(70*1600+1500)+3]);
  assert(full.pixels[4*(930*1600+100)+3]);
  const [detail]=context.project(points,[0,0,.2],0,0,true,{
    viewport:{center:[.7,.43],w:150,h:100,pitch:1}
  });
  assert.equal(detail.count,1);
  assert(detail.pixels[4*(50*150+75)+3]);
  const [vertical]=context.project(points,[0,0,.2],0,0,false);
  assert.equal(vertical.count,0);
});

test("overhead zoom anchors the cursor and panning follows both screen axes",()=>{
  const ui={devicePixelRatio:2};
  vm.runInNewContext(editor.slice(editor.indexOf("let mapCenter="),editor.indexOf("function mapControls(")),ui);
  for(const yaw of [-Math.PI/2,.41,Math.PI]){
    const m=ui.mapView(1120,315,yaw,[.64,.07,1.1,1.4,0]);
    const u=Math.cos(yaw),v=Math.sin(yaw);
    assert(Math.abs(m.scale*(1.1*Math.abs(u)+1.4*Math.abs(v)))<=1120);
    assert(Math.abs(m.scale*(1.4*Math.abs(u)+1.1*Math.abs(v)))<=315);
    for(const ratio of [.5,1,2.5]){
      const view={...m,u,v},dx=-145,dy=79;
      const [x,y]=ui.offsetCenter(view,dx*(1/ratio-1),dy*(1/ratio-1));
      const px=view.center[0]+(dx*u+dy*v)/view.scale;
      const py=view.center[1]+(dx*v-dy*u)/view.scale;
      assert(Math.abs(((px-x)*u+(py-y)*v)*view.scale*ratio-dx)<1e-7);
      assert(Math.abs(((px-x)*v-(py-y)*u)*view.scale*ratio-dy)<1e-7);
    }
  }
});

test("top view pins the grid and cloud while editing and drags both projected jaws at 2x DPR",()=>{
  const strokes=[],actions=[],jobs=[];
  const g=new Proxy({fillRect:(...args)=>strokes.push(args)},{
    get:(obj,key)=>obj[key]??(()=>{})
  });
  const plot={getBoundingClientRect:()=>({left:0,top:0}),clientWidth:900,clientHeight:380,style:{},getContext:()=>g,
    setPointerCapture(){},hasPointerCapture(){return false}};
  const slice={index:0,tip:{},canvas:plot};
  const t={point:[.4,.12,.2],tcp:[.4,.12,.23],height:0,workArea:[.55,0,1.1,1.4,0]};
  const ui={state:{vision:{fused:true},side:"left",revision:5,cameraEdit:t},
    mode:()=>"top",following:()=>false,editing:()=>true,devicePixelRatio:2,
    slices:[slice],drag:null,profileDrag:null,ghost:null,pref:{open:true,mm:2,eyes:7},
    pending:false,busy:false,packet:null,sectionData:{planes:[{origin:[.4,.12]}]},revision:0,epoch:0,
    requested:"",lastBox:"",worker:{postMessage:m=>jobs.push(m)},visibility:{},
    refPose:()=>({center:[.4,.12,.2],yaw:-Math.PI/2}),drawPlane:()=>1,drawActual(){},
    action:(k,args)=>actions.push([k,args]),timer:0,setTimeout(){},clearTimeout(){},queue(){}};
  for(const [start,end] of [
    ["let mapCenter=","function mapControls("],["function profileMove(","const note=el("],
    ["const add=(","const rotate="],["function occluded(","function paint("],
    ["function headRightYaw(","function volume("],["function section(","function readout("]
  ]) vm.runInNewContext(editor.slice(editor.indexOf(start),editor.indexOf(end,editor.indexOf(start))),ui);
  ui.locateHand("target");
  vm.runInNewContext("mapZoom=6",ui);
  const render=()=>{
    strokes.length=0;
    ui.requestCut(t);
    ui.busy=false;
    const jaws=[-1,1].map(s=>({jaw:true,pts:[[-1,-1],[1,-1],[1,1],[-1,1]]
      .map(([x,y])=>[t.point[0]+x*.01,t.point[1]+s*.04+y*.009,t.point[2]])}));
    ui.section(slice,t,jaws);
    return strokes.slice();
  };
  const grid=render(),start=slice.view.handle;
  t.point[0]+=.02;t.point[1]-=.01;t.point[2]+=.03;
  assert.deepEqual(render(),grid);
  assert.equal(jobs.length,1);
  const v=slice.view;
  assert(Math.abs(v.handle[0]-start[0]-.01*v.scale)<1e-8);
  assert(Math.abs(v.handle[1]-start[1]+.02*v.scale)<1e-8);
  assert.equal(v.shapes.length,2);
  const event=(x,y)=>({offsetX:x,offsetY:y,clientX:x,clientY:y,button:0,pointerId:1,preventDefault(){}});
  for(const s of [-1,1]){
    const e=event(v.handle[0]+s*.04*v.scale,v.handle[1]);
    assert(Math.abs(e.offsetX-v.handle[0])>24);
    plot.onpointerdown(e);
    assert(ui.profileDrag);
    plot.onpointerup({...e,clientX:e.clientX+.01*v.scale});
    assert.equal(actions.at(-1)[0],"sample");
    assert(Math.abs(actions.at(-1)[1][1]-t.point[1]+.01)<1e-8);
    assert.equal(actions.at(-1)[1][2],t.point[2]);
    ui.ghost=null;
  }
  const blank=event(10,10);
  plot.onpointerdown(blank);
  assert.equal(ui.profileDrag,null);
  plot.onpointerup({...blank,clientX:90});
  assert.notDeepEqual(render(),grid);
  assert.equal(actions.length,2);
  assert.equal(jobs.length,2);
});
