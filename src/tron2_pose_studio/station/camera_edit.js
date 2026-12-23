// One decoded image per camera. Every overlay and pick uses its own frame's extrinsics.
const videoEditor = (() => {
  const eyes = Object.keys(cameraNames), main = host.querySelector("main");
  const prefKey = "tron2.video.v1", optics = {}, layers = {}, controls = {};
  const defaults = {main:"head",render:"minimal", rings:false, path:true, dots:false, cross:false, open:true, eyes:7, rgb:true, maxCm:81};
  let pref = {...defaults};
  try { Object.assign(pref, JSON.parse(localStorage.getItem(prefKey))); } catch {}
  if (![...eyes, "3d"].includes(pref.main)) pref.main = "head";
  const persist = () => {try {localStorage.setItem(prefKey,JSON.stringify(pref));} catch {}};
  let active = "", frameId = 0, parts = {}, points = [], drag = null, ghost = null, ringHandles = [];
  let generation, wheel = 0, timer = 0, lastTime = 0, highlighted = [];
  const el = (parent, tag, id, html="") => {
    const child = document.createElement(tag);
    child.id = id;
    child.innerHTML = html;
    parent.append(child);
    return child;
  };
  const command = (parent, name, text, fn) => {
    const b = controls[name] = el(parent, "button", "cam-"+name, bi(text));
    b.title = text.replace("|"," · ");
    b.onclick = e => {e.stopPropagation(); fn()};
    return b;
  };
  const stage = el(main, "div", "cameraStage");
  const top = el(main, "div", "cameraToolsTop");
  const bottom = el(main,"div","cameraToolsBottom");
  const three = el(feeds, "button","viserSelect",'<span class="line">'+bi("三维空间|3D view")+' ↗</span><span class="slot"></span>');
  const slot = three.lastElementChild;
  const badge = el(stage, "button", "camStatus");
  const title = el(top,"div","camName");
  top.className = bottom.className = "optics";
  const actions = el(get("poseEditor").firstElementChild,"div","goalActions");
  actions.className="optics";
  const profile=el(host,"div","profilePane");
  profile.hidden=true;
  const split=el(profile,"div","profileSplit");
  split.title="上下拖动改变剖面高度 · Drag to resize";
  const row=el(profile,"div","profileHeader");
  const fold=command(row,"fold","指尖剖面|Tip profiles",()=>toggle("open"));
  if(!["ortho","top","slice"].includes(pref.projection))pref.projection="ortho";
  const modes=el(row,"div","projectionModes"), centers=el(row,"div","projectionCenter");
  const modesText={ortho:"正交投影|Orthographic",top:"俯视投影|Top view",slice:"精确剖面|Slice"};
  for(const [key,text] of Object.entries(modesText)){
    command(modes,key,text,()=>{cancelProfile();toggle("projection",key)});
  }
  for(const [key,text] of [["current","当前夹爪|Current"],["target","目标夹爪|Target"]]){
    command(centers,key,text,()=>{
      cancelProfile();
      if(mode()==="top")locateHand(key);
      toggle("follow",key==="current");
    });
  }
  const info=el(profile,"div","profileInfo");
  const values=el(info,"div","profileValues");
  const heightKey=el(info,"div","heightKey","低 Low <i></i> 高 High");
  heightKey.title="颜色表示离桌高度，最高色对应 16.6 cm 及以上 · Height above table, capped at 16.6 cm";
  const mode=()=>state?.vision.fused ? pref.projection : "slice";
  const following=()=>!!(state?.vision.fused && pref.follow);
  const refPose=()=>sectionData?.revision===revision?sectionData.pose:null;
  const axes=el(row,"div","profileAxis");
  // Local display controls. Never switch off a stream or change the goal.
  const filters=el(profile,"div","profileFilters");
  const sources=el(filters,"div","profileSources");
  const sourceLabels=["头部|Head","左腕|Left wrist","右腕|Right wrist"];
  sourceLabels.forEach((label,i)=>{
    const b=command(sources,"eye"+i,label,()=>toggle("eyes",pref.eyes^(1<<i)));
    b.title+=" · 多选 / Select multiple";
  });
  const colors=el(filters,"div","profileColors");
  command(colors,"rgb","原色|RGB",()=>toggle("rgb",true));
  command(colors,"height","高度|Height",()=>toggle("rgb",false));
  const ceiling=el(filters,"label","profileCeiling",bi("离桌上限|Max height"));
  const limit=el(ceiling,"input","profileMax");
  limit.type="range";limit.min=0;limit.max=81;limit.step=1;
  limit.setAttribute("aria-label","离桌高度上限 · Maximum height above table");
  const limitValue=el(ceiling,"output","profileMaxValue");
  limit.oninput=()=>toggle("maxCm",limit.valueAsNumber);
  const grid=el(profile,"div","profileGrid");
  const slices=["long","across"].map((key,index)=>{
    const wrap=el(grid,"div","slice-"+key);
    const bar=el(wrap,"div","bar-"+key);
    const label=index?"横向|Across":"纵向|Along";
    command(bar,key,label,()=>mode()==="top"?zoomMap(0):toggle("focus",pref.focus===key?"":key));
    const tip=el(bar,"span","tick-"+key);
    const canvas=el(wrap,"canvas",index?"profileCross":"profilePlot");
    return {wrap,canvas,key,tip,index};
  });
  // Fit the table or pin a base-frame XY. Editing a pose never moves the map.
  let mapCenter=null, mapZoom=1, overhead=false, locateMeasured=false;
  function locateHand(key){
    locateMeasured=key==="current";
    if(!locateMeasured)mapCenter=state.cameraEdit.point.slice(0,2);
    else pending=true;
  }
  function mapView(w,h,yaw,area){
    // The real hardware collision plane can extend metres beyond the cameras.
    // Fit the reachable region there, or the complete finite task table.
    const [x,y,l,b,a]=area??[.55,0,1.1,1.4,0];
    const finite=l!==2 || b!==4;
    const center=mapCenter??(finite?[x,y]:[.55,0]);
    const c=Math.abs(Math.cos(yaw-a)),s=Math.abs(Math.sin(yaw-a));
    const length=finite?l:1.1,width=finite?b:1.4;
    const scale=.96*mapZoom*Math.min(w/(length*c+width*s),h/(length*s+width*c));
    // At overview, avoid allocating a texture much larger than the display.
    // Zooming in automatically restores the 1 mm raster.
    const pitch=Math.max(1,1000/(scale*Math.max(2,devicePixelRatio)));
    return {center,scale,pitch,w:2*Math.ceil(w*500/(scale*pitch)),h:2*Math.ceil(h*500/(scale*pitch))};
  }
  function offsetCenter(view,dx,dy){
    const {center,scale,u,v}=view;
    return [center[0]-(u*dx+v*dy)/scale,center[1]-(v*dx-u*dy)/scale];
  }
  function mapControls(){
    controls.scale.textContent=Number(mapZoom.toFixed(2))+"×";
    controls.out.disabled=mapZoom<=.25;controls.in.disabled=mapZoom>=24;
  }
  function zoomMap(factor,x=0,y=0){
    if(profileDrag||pan)return;
    const view=slices[0].view;
    locateMeasured=false;
    if(!factor){mapZoom=1;mapCenter=null}
    else{
      const z=Math.max(.25,Math.min(24,mapZoom*factor));
      if(view?.top && (x||y)){
        // Trackpad events may arrive more often than animation frames.
        const {clientWidth:w,clientHeight:h}=slices[0].canvas;
        const map=mapView(w,h,view.pose.yaw,state.cameraEdit.workArea);
        mapCenter=offsetCenter({...view,...map},x*(mapZoom/z-1),y*(mapZoom/z-1));
      }
      mapZoom=z;
    }
    mapControls();queue();
  }
  const zooms=[1,1.5,2,3];
  if(!zooms.includes(pref.zoom))pref.zoom=1;
  if(!["long","across"].includes(pref.focus))pref.focus="";
  if(!Number.isFinite(pref.fraction))pref.fraction=.35;
  for(const [key,text,by] of [["out","−",-1],["scale","1×",0],["in","+",1]]){
    const b=command(axes,key,text,()=>mode()==="top" ? zoomMap(by?1.5**by:0)
      : toggle("zoom",by?zooms[zooms.indexOf(pref.zoom)+by]:1));
    b.title=by===0?"恢复比例 · Reset scale":by<0?"缩小 · Zoom out":"放大 · Zoom in";
  }
  let resizing=null,profileDrag=null;
  const room=()=>Math.max(0,feedRail.clientHeight);
  function layoutProfiles(){
    const available=room();
    const fraction=mode()==="top" ? (pref.topFraction??.47) : pref.fraction;
    const height=pref.open?Math.min(Math.max(216,available*fraction),Math.max(180,available-307)):46;
    document.body.style.setProperty("--slices",Math.round(height)+"px");
  }
  function showProfiles(live){
    const wantTop=!!(live && pref.open && mode()==="top");
    if(!wantTop)locateMeasured=false;
    if(wantTop!==overhead){
      overhead=wantTop;send("view",["overhead",wantTop]);
    }
    profile.hidden = !live;
    host.classList.toggle("hasProfiles",live);
    if(!live)return;
    layoutProfiles();
    fold.setAttribute("aria-expanded",String(!!pref.open));
    const topView=mode()==="top", follow=following();
    modes.hidden=centers.hidden=!state.vision.fused;
    split.hidden=axes.hidden=grid.hidden=info.hidden=!pref.open;
    widthControl.hidden=mode()!=="slice";
    if(!pref.open)modes.hidden=centers.hidden=true;
    filters.hidden=!state.vision.fused||!pref.open;
    heightKey.hidden=filters.hidden||pref.rgb;
    ceiling.hidden=!topView;
    sourceLabels.forEach((_,i)=>controls["eye"+i].setAttribute("aria-pressed",String(!!(pref.eyes&(1<<i)))));
    controls.rgb.setAttribute("aria-pressed",String(pref.rgb));
    controls.height.setAttribute("aria-pressed",String(!pref.rgb));
    limit.value=pref.maxCm;
    limit.style.setProperty("--fill",pref.maxCm/81*100+"%");
    limitValue.textContent=pref.maxCm===81?"全部 All":pref.maxCm+" cm";
    limit.setAttribute("aria-valuetext",limitValue.textContent);
    for(const key of Object.keys(modesText))
      controls[key].setAttribute("aria-pressed",String(mode()===key));
    controls.current.setAttribute("aria-pressed",String(follow));
    controls.target.setAttribute("aria-pressed",String(!follow));
    profile.classList.toggle("topView",topView);
    const axisTitle=topView?"全景|Fit table":"纵向|Along";
    if(controls.long.dataset.title!==axisTitle){
      setBi(controls.long,axisTitle); controls.long.dataset.title=axisTitle;
    }
    controls.long.disabled=false;
    if(topView)mapControls();
    else{
      controls.scale.textContent=pref.zoom+"×";
      controls.out.disabled=pref.zoom===1;controls.in.disabled=pref.zoom===3;
    }
    controls.scale.title=topView?"全景适配 · Fit workspace":"恢复比例 · Reset scale";
    for(const {wrap,key,canvas} of slices){
      canvas.title=(topView?"拖黄色夹爪移动目标，拖空白平移，滚轮缩放，双击复位 · Drag yellow gripper or pan background, scroll to zoom, double-click to fit":
        "拖黄色夹爪水平移动或升降 · Drag target sideways or vertically")+" · Shift 单轴 / Lock axis";
      wrap.hidden=topView ? key==="across" : !!pref.focus&&pref.focus!==key;
      const solo=!topView && pref.focus===key;
      controls[key].setAttribute("aria-pressed",String(solo));
      controls[key].title=topView?"恢复全景，头部相机同向 · Fit table, head-aligned":solo?"双图 · Show both":"单图放大 · Expand";
    }
  }
  split.onpointerdown=e=>{
    if(e.button!==0)return;
    resizing={y:e.clientY,h:profile.offsetHeight,id:e.pointerId};
    split.setPointerCapture(e.pointerId);
  };
  split.onpointermove=e=>{
    if(resizing?.id!==e.pointerId)return;
    pref[mode()==="top"?"topFraction":"fraction"]=Math.min(.65,Math.max(.2,(resizing.h+resizing.y-e.clientY)/room()));
    layoutProfiles();
  };
  split.onlostpointercapture=()=>{resizing=null;persist()};
  split.ondblclick=()=>mode()==="top"?toggle("topFraction",.47):toggle("fraction",.35);
  // Invert the two displayed unit axes, leaving the unobserved coordinate alone.
  function profileMove(view,dx,dy,lock){
    let right=Math.round(dx*1000/view.scale),up=Math.round(-dy*1000/view.scale);
    if(lock){
      if(Math.abs(dx)>Math.abs(dy))up=0;
      else right=0;
    }
    const {u,v,top}=view;
    const across=top?up:0;
    return {right,up,delta:[(right*u-across*v)/1000,(right*v+across*u)/1000,top?0:up/1000]};
  }
  // Use the exact silhouettes and guide segments from the last paint.
  // Each jaw is convex. Leave the gap between the jaws available for panning.
  function onTarget(view,x,y){
    if(Math.hypot(x-view.handle[0],y-view.handle[1])<=24)return true;
    return view.shapes?.some(poly=>{
      let positive=false,negative=false;
      for(let i=0;i<poly.length;i++){
        const [a,b]=poly[i],[c,d]=poly[(i+1)%poly.length];
        const dx=c-a,dy=d-b,cross=(x-a)*dy-(y-b)*dx;
        if(cross>0)positive=true;
        if(cross<0)negative=true;
        const t=Math.max(0,Math.min(1,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1)));
        if(Math.hypot(x-a-t*dx,y-b-t*dy)<=10)return true;
      }
      return poly.length>=3 && positive!==negative;
    })??false;
  }
  let pan=null;
  function cancelProfile(){
    if(pan){
      const {plot,id}=pan;
      pan=null;plot.style.cursor="";
      if(plot.hasPointerCapture(id))plot.releasePointerCapture(id);
    }
    if(!profileDrag)return;
    const {plot,id}=profileDrag;
    profileDrag=null;ghost=null;
    plot.style.cursor="";
    if(plot.hasPointerCapture(id))plot.releasePointerCapture(id);
    pending=true;
    queue();
  }
  function commitGhost(key,args){
    ghost.pending=true;ghost.revision=state.revision;
    action(key,args);
    clearTimeout(timer);
    timer=setTimeout(()=>{if(ghost?.pending){ghost=null;queue()}},600);
  }
  for(const slice of slices){
    const plot=slice.canvas;
    // Match the same CSS pixel coordinates used by the drag delta at every DPR.
    const local=e=>{
      const rect=plot.getBoundingClientRect();
      return [e.clientX-rect.left,e.clientY-rect.top];
    };
    const over=e=>slice.view && onTarget(slice.view,...local(e));
    const hit=e=>over(e) && editing() && !drag && !ghost?.pending &&
      slice.view.revision===state.revision && slice.view.mode===mode() && slice.view.follow===following();
    plot.onwheel=e=>{
      if(!slice.view?.top || mode()!=="top")return;
      e.preventDefault();e.stopPropagation();
      const delta=e.deltaY*(e.deltaMode?18:1)*(e.ctrlKey?5:1);
      const [x,y]=local(e);
      zoomMap(Math.exp(-Math.max(-1,Math.min(1,delta*.002))),x-plot.clientWidth/2,y-plot.clientHeight/2);
    };
    plot.ondblclick=e=>{
      if(mode()==="top" && !over(e))zoomMap(0);
    };
    plot.onpointerdown=e=>{
      if(profileDrag)return;
      if(slice.view?.top && slice.view.center && mode()==="top" && !pan &&
          (e.button===1 || (e.button===0 && !over(e)))){
        e.preventDefault();
        locateMeasured=false;
        pan={plot,id:e.pointerId,view:slice.view,x:e.clientX,y:e.clientY};
        plot.setPointerCapture(e.pointerId);plot.style.cursor="grabbing";return;
      }
      if(pan||e.button!==0||!hit(e))return;
      e.preventDefault();
      profileDrag={id:e.pointerId,plot,x:e.clientX,y:e.clientY,target:state.cameraEdit,
        side:state.side,revision:state.revision,view:slice.view};
      plot.setPointerCapture(e.pointerId);
      plot.style.cursor="grabbing";queue();
    };
    plot.onpointermove=e=>{
      if(pan?.plot===plot && pan.id===e.pointerId){
        mapCenter=offsetCenter(pan.view,e.clientX-pan.x,e.clientY-pan.y);
        queue();return;
      }
      const d=profileDrag;
      if(!d){
        const cursor=hit(e)?"grab":slice.view?.top?"move":"";
        if(cursor!==plot.style.cursor){plot.style.cursor=cursor;queue()}
        return;
      }
      if(e.pointerId!==d.id||plot!==d.plot)return;
      d.move=profileMove(d.view,e.clientX-d.x,e.clientY-d.y,e.shiftKey);
      const {delta}=d.move,t=d.target;
      ghost={...t,tcp:add(t.tcp,delta),point:add(t.point,delta)};
      queue();
    };
    plot.onpointerleave=()=>{
      if(!profileDrag && !pan){plot.style.cursor="";queue()}
    };
    plot.onpointerup=e=>{
      if(pan?.plot===plot && pan.id===e.pointerId){
        plot.onpointermove(e);pan=null;plot.style.cursor="";return;
      }
      const d=profileDrag;
      if(!d||e.pointerId!==d.id||plot!==d.plot)return;
      plot.onpointermove(e);
      const preview=ghost;
      cancelProfile();
      if((d.move.right||d.move.up)&&editing()&&d.side===state.side&&state.revision===d.revision){
        ghost=preview;
        commitGhost("sample",ghost.point);
      }
    };
    plot.onpointercancel=plot.onlostpointercapture=e=>{
      if(pan?.plot===plot && pan.id===e.pointerId){pan=null;plot.style.cursor=""}
      if(profileDrag?.plot===plot && profileDrag.id===e.pointerId)cancelProfile();
    };
  }
  const note=el(bottom,"div","videoHelp");
  const steps=el(bottom,"div","camSteps",bi("滚轮升降 5 mm · ⇧ 1 mm|Scroll Z · Shift fine"));
  steps.title="工具轴步长 5 mm · Tool step 5 mm [ / ]";
  const action = (key,args)=>send("cameraEdit",[key,state.side,args]);
  const editing=()=>state?.page==="workspace" && !lab && get("program").hidden &&
    !state.vision.inspect && !state.io?.busy && targetMode==="pose";
  function choice(name) {
    cancelProfile();
    closePops(); zoomFeed("");
    pref.main=name; persist(); armSurface(false); sync();
  }
  function toggle(k,v){
    pref[k]=v??!pref[k];
    // A display-only change keeps the previous raster and its axes valid
    // while the worker processes the latest slider position.
    if(["maxCm","eyes","rgb"].includes(k))pending=true;
    persist();sync();
  }
  three.onclick=e=>{e.stopPropagation();choice("3d")};
  const hints={
    ok:"已找到从当前起点出发的路径|Path from current start found",
    preview:"终点可用，点击规划路径|Endpoint clear · Plan path to check route",
    no_ik:"尝试调整位置或夹爪朝向|Try changing position or orientation",
    bound:"目标太远，请移近机器人|Move closer to the robot",
    timeout:"在时限内未找到路径，可以重试|No path yet · Retry planning",
    invalid_start:"检查反馈起点与碰撞信息|Check start feedback and contacts",
    endpoint_collision:"检查夹指高度和手腕位置|Check finger height and wrist position"
  };
  badge.onclick=e=>{e.stopPropagation();toast(collisionLabel(state)||hints[state.status]||statusLabels[state.status]||statusLabels.failed)};
  for(const [key,label] of [["minimal","精简|Minimal"],["full","完整|Full"],["off","隐藏|Hide"]])
    command(top,key,label,()=>toggle("render",key));
  el(top,"div","topSpace").className="space";
  for(const [key,label] of [["rings","旋转环|Rings"],["path","轨迹|Path"],["dots","可达点|Reach"]])
    command(top,key,label,()=>toggle(key));
  el(bottom,"div","camSpace").className="space";
  command(bottom,"back","后退|− Tool",()=>shift("tool",-.005));
  command(bottom,"forward","前进|+ Tool",()=>shift("tool",.005));
  for(const [key,label] of [["undo","撤销|Undo"],["redo","重做|Redo"]])
    command(actions,key,label,()=>action("history",key)).title=label.replace("|"," · ");
  function shift(axis,d){if(editing()) action("translate",[axis,d]);}
  function size(){
    if(!active)return;
    const rect=slot.getBoundingClientRect();
    for(const [name,v] of Object.entries({x:rect.x,y:rect.y,w:rect.width,h:rect.height}))
      document.body.style.setProperty("--slot-"+name, v+"px");
    const photo=get("tile"+active).querySelector(".photo"), cam=optics[active];
    const bar=bottom.offsetHeight;
    main.style.setProperty("--cam-bottom",bar+"px");
    const space=Math.max(1,stage.clientHeight-top.offsetHeight-bar-67);
    const ratio=cam?cam.w/cam.h:4/3, width=Math.min(stage.clientWidth,space*ratio);
    Object.assign(photo.style,{width:width+"px",height:width/ratio+"px",
      left:(stage.clientWidth-width)/2+"px",top:top.offsetHeight+(space-width/ratio)/2+"px"});
  }
  const observer=new ResizeObserver(()=>{if(!profile.hidden)layoutProfiles();size();queue()});
  for(const item of [slot,stage,top,bottom,feedRail,...slices.map(s=>s.canvas)])observer.observe(item);
  lifecycle.signal.addEventListener("abort",()=>{observer.disconnect();clearTimeout(timer);cancelAnimationFrame(frameId)});
  function sync(){
    if(!state)return;
    const live=!feedRail.hidden && !lab && state.page==="workspace" && get("program").hidden;
    const e=state.cameraEdit;
    if(generation!==state.sources?.generation){
      cancelProfile();
      generation=state.sources?.generation;
      clearVolume();
      drag=ghost=null;
    }
    if(!state.vision.stamp&&sectionData)clearVolume();
    if(!state.vision.stamp)for(const name of eyes)delete optics[name];
    const primary=live&&pref.main!=="3d"?pref.main:"";
    if(primary!==active){
      stopCameraKeys();
      if(active){
        const tile=get("tile"+active);
        tile.querySelector(".photo").removeAttribute("style");
        feeds.insertBefore(tile,three);
      }
      active=primary; drag=ghost=null;highlighted=[];
      if(active){
        stage.prepend(get("tile"+active));
        setBi(title,cameraNames[active]);
      }
      host.classList.toggle("videoMain",!!active);
    }
    for(const n of [three,stage,top,bottom])n.hidden=!active;
    if(profileDrag&&(!live||!pref.open||!editing()||mode()!==profileDrag.view.mode||profileDrag.side!==state.side||profileDrag.revision!==state.revision))cancelProfile();
    showProfiles(live);
    controls.undo.disabled=!e?.undo;
    controls.redo.disabled=!e?.redo;
    for(const k of ["minimal","full","off","rings","path","dots"])
      controls[k].setAttribute("aria-pressed",String(
        ["minimal","full","off"].includes(k)?pref.render===k:!!pref[k]));
    for(const name of eyes) layers[name].hidden=!live;
    if(!editing()||drag?.side&&drag.side!==state.side)drag=ghost=null;
    if(ghost?.pending && state.revision!==ghost.revision) ghost=null;
    if(drag && state.revision!==drag.revision)drag=ghost=null;
    for(const k of ["forward","back"])controls[k].disabled=!editing();
    if(active && e){
      const pick=e.anchor?.kind;
      const message=!editing()?"切换到目标位姿编辑|Select TCP pose to edit":
        pick==="plane"?"无深度 · 保持高度|No depth · Fixed Z":
        pick==="near"?"邻近深度估算|Nearby depth estimate":
        pick==="direct"?"实测表面|Measured surface":"单击选点 · 拖动平移|Click to pick · Drag to move";
      setBi(note,message);note.style.color=["near","plane"].includes(pick)?"var(--gold)":"";
      size();
    }
    queue();
  }

  // Metres in base_Link. R is row-major, tool +X is the approach direction.
  const add=(a,b)=>a.map((v,i)=>v+b[i]), sub=(a,b)=>a.map((v,i)=>v-b[i]);
  const mul=(a,k)=>a.map(v=>k*v),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const apply=(m,p)=>m.map(row=>dot(row,p));
  const column=(m,j)=>m.map(row=>row[j]);
  const rotate=(m,n)=>m.map(row=>row.map((_,j)=>dot(row,column(n,j))));
  function turn(m,i,angle){
    const r=[[1,0,0],[0,1,0],[0,0,1]],u=(i+1)%3,v=(i+2)%3;
    r[u][u]=r[v][v]=Math.cos(angle);r[v][u]=Math.sin(angle);r[u][v]=-r[v][u];
    return rotate(m,r);
  }
  function quaternion(m){
    const [[a,b,c],[d,e,f],[g,h,i]]=m;
    const q=[1+a-e-i,1-a+e-i,1-a-e+i,1+a+e+i];
    const j=q.indexOf(Math.max(...q));
    return [[q[0],b+d,c+g,h-f],[b+d,q[1],f+h,c-g],[c+g,f+h,q[2],d-b],[h-f,c-g,d-b,q[3]]][j]
      .map(x=>x/(2*Math.sqrt(q[j])));
  }
  function distortion(x,y,D){
    if(!D?.length)return [x,y];
    const [k1,k2,p1,p2,k3=0,k4=0,k5=0,k6=0]=D,r=x*x+y*y;
    const s=(1+r*(k1+r*(k2+r*k3)))/(1+r*(k4+r*(k5+r*k6)));
    return [x*s+2*p1*x*y+p2*(r+2*x*x),y*s+p1*(r+2*y*y)+2*p2*x*y];
  }
  function undistort(x,y,D){
    let u=x,v=y;
    if(D?.length)for(let i=0;i<5;i++){
      const [a,b]=distortion(u,v,D);u+=x-a;v+=y-b;
    }
    return [u,v];
  }
  function project(c,p){
    const t=c.t,k=c.k,x=p[0]-t[3],y=p[1]-t[7],z=p[2]-t[11];
    const d=x*t[2]+y*t[6]+z*t[10];
    const [u,v]=distortion((x*t[0]+y*t[4]+z*t[8])/d,(x*t[1]+y*t[5]+z*t[9])/d,c.dist);
    return [u*k[0]+k[2],v*k[4]+k[5],d];
  }
  function fixedHeight(c,u,v,z){
    const k=c.k,t=c.t,[x,y]=undistort((u-k[2])/k[0],(v-k[5])/k[4],c.dist);
    const d=(z-t[11])/(t[8]*x+t[9]*y+t[10]);
    if(!Number.isFinite(d)||d<=0||d>3)return;
    return [t[3]+d*(t[0]*x+t[1]*y+t[2]),t[7]+d*(t[4]*x+t[5]*y+t[6]),z];
  }
  function unpack(text,Type){
    const raw=atob(text),bytes=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
    return new Type(bytes.buffer);
  }
  function depth(c){
    if(!c.z||c.buffer)return;
    const zs=unpack(c.z,Uint16Array),w=Math.ceil(c.w/c.step);
    const rgb=c.buffer=new Float32Array(w*Math.ceil(c.h/c.step));
    c.width=w;
    const xyz=c.xyz=new Float32Array(zs.length*3);
    let n=0;
    const t=c.t,k=c.dk||c.k,R=c.rot,T=c.trans;
    for(let i=0;i<zs.length;i++){
      const d=zs[i]*.001;
      if(d<.035||d>2) continue;
      const u=(i%c.cols)*c.step,v=Math.floor(i/c.cols)*c.step;
      let x=(u-k[2])/k[0],y=(v-k[5])/k[4],z=d,j=i;
      if(R){
        const a=x*d,b=y*d;
        x=R[0]*a+R[3]*b+R[6]*d+T[0];y=R[1]*a+R[4]*b+R[7]*d+T[1];z=R[2]*a+R[5]*b+R[8]*d+T[2];
        const col=Math.round((x*c.k[0]/z+c.k[2])/c.step), row=Math.round((y*c.k[4]/z+c.k[5])/c.step);
        if(col<0||row<0||col>=w||row>=rgb.length/w)continue;
        j=row*w+col;
      } else {
        if(c.dist)[x,y]=undistort(x+.5/k[0],y+.5/k[4],c.dist);
        x*=d;y*=d;
      }
      if(!rgb[j]||z<rgb[j])rgb[j]=z;
      xyz[n++]=x*t[0]+y*t[1]+z*t[2]+t[3];
      xyz[n++]=x*t[4]+y*t[5]+z*t[6]+t[7];
      xyz[n++]=x*t[8]+y*t[9]+z*t[10]+t[11];
    }
    c.count=n;
  }
  function occluded(c,p){
    if(c.skew>50)return false;
    if(!c.buffer){
      const d=visibility[c.name];
      if(!d||Math.abs(visibleSerial-c.serial)>2)return false;
      const x=Math.round(p[0]),y=Math.round(p[1]);
      if(x<0||x>=d.w||y<0)return false;
      const z=d.z[x+y*d.w];
      return z>0&&p[2]>z*.001+.008;
    }
    const x=Math.round(p[0]/c.step),y=Math.round(p[1]/c.step);
    if(x<0||x>=c.width||y<0)return false;
    const z=c.buffer[x+y*c.width];
    return z>0&&p[2]>z+.008;
  }
  function hull(pts){
    const half=items=>{
      const a=[];
      for(const p of items){
        while(a.length>1){
          const l=a.at(-1),b=a.at(-2);
          if((l[0]-b[0])*(p[1]-b[1])>(l[1]-b[1])*(p[0]-b[0]))break;
          a.pop();
        }
        a.push(p);
      }
      return a;
    };
    pts.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
    return half(pts).slice(1).concat(half(pts.reverse()).slice(1));
  }
  const gold="#ffda4a";
  function outline(t){
    const groups=[];
    for(const [name,vertices] of Object.entries(parts)){
      groups.push({jaw:name.includes("jaw"), pts:vertices.map(p=>add(t.tcp,apply(t.rotation,p)))});
    }
    groups.guide=toolGuide(t,groups);
    return groups;
  }
  function line(ctx,c,a,b,color,width=2){
    if(!a||!b||a[2]<=.01||b[2]<=.01)return;
    const n=Math.min(96,Math.max(1,Math.ceil(Math.hypot(a[0]-b[0],a[1]-b[1])/5)));
    ctx.strokeStyle=color;ctx.lineWidth=width;
    for(const behind of [false,true]){
      ctx.beginPath();
      let prev=a;
      for(let i=1;i<=n;i++){
        const f=i/n,p=[a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f,1/((1-f)/a[2]+f/b[2])];
        if(occluded(c,p)===behind&&(!behind||i%2)){
          ctx.moveTo(prev[0],prev[1]);ctx.lineTo(p[0],p[1]);
        }
        prev=p;
      }
      ctx.globalAlpha=behind?.44:1;ctx.stroke();
    }
    ctx.globalAlpha=1;
  }
  function disk(ctx,x,y,r,color){
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
  }
  function arrow(ctx,c,a,b,color){
    if(a[2]<=.01||b[2]<=.01)return;
    line(ctx,c,a,b,color,3);
    const dir=Math.atan2(b[1]-a[1],b[0]-a[0]);
    for(const angle of [dir-.48,dir+.48])line(ctx,c,b,[b[0]-10*Math.cos(angle),b[1]-10*Math.sin(angle),b[2]],color,3);
  }
  // A projected U with a distinct wrist end and real jaw outlines. Recompute
  // its endpoints from the moving jaw meshes, including changes in aperture.
  function toolGuide(t,groups){
    const axis=column(t.rotation,0);
    const jaws=groups.filter(g=>g.jaw).map(({pts})=>{
      const a=pts.map(p=>dot(sub(p,t.tcp),axis));
      const lo=Math.min(...a),hi=Math.max(...a);
      const mean=points=>mul(points.reduce(add,[0,0,0]),1/points.length);
      const root=mean(pts.filter((p,i)=>a[i]<lo+(hi-lo)*.16));
      const tip=mean(pts.filter((p,i)=>a[i]>hi-(hi-lo)*.09));
      return {root,tip};
    });
    if(jaws.length!==2)return;
    const hub=mul(add(jaws[0].root,jaws[1].root),.5);
    return {jaws,hub,wrist:add(hub,mul(axis,-.035))};
  }
  function drawTool(g,c,pixel,t,groups,labels,ratio=1,section=false){
    const shapes=section?[]:null;
    const guide=groups.guide,p=pixel(t.point),ink="#111a2a",metal="#dbeaff";
    const width=Math.max(1,Math.min(3,ratio));
    g.save();g.lineCap="round";g.lineJoin="round";
    const stroke=(a,b,color,size)=>{
      line(g,c,a,b,ink,width*(size+2));line(g,c,a,b,color,width*size);
    };
    const label=(x,y,text)=>{
      g.font="600 "+Math.round(11*width)+"px system-ui";
      g.textAlign="center";g.textBaseline="middle";
      const w=g.measureText(text).width+12*width;
      g.fillStyle="#101c2dee";g.beginPath();g.roundRect(x-w/2,y-10*width,w,20*width,5*width);g.fill();
      g.fillStyle=metal;g.fillText(text,x,y);
    };
    for(const group of groups){
      if(!group.jaw&&(section||pref.render!=="full"))continue;
      const poly=hull(group.pts.map(pixel).filter(v=>v[2]>.01));
      if(!poly.length)continue;
      if(group.jaw){
        shapes?.push(poly);
        g.beginPath();for(const q of poly)g.lineTo(q[0],q[1]);g.closePath();
        g.fillStyle="#ffd84a24";g.fill();
      }
      for(let i=0;i<poly.length;i++){
        const a=poly[i],b=poly[(i+1)%poly.length];
        if(group.jaw)stroke(a,b,gold,1.55);
        else line(g,c,a,b,"#ffe6a5",width);
      }
    }
    if(guide){
      const hub=pixel(guide.hub),back=pixel(guide.wrist);
      if(back[2]>.01&&hub[2]>.01){
        const roots=guide.jaws.map(j=>pixel(j.root));
        shapes?.push(roots,[back,hub]);
        stroke(roots[0],roots[1],metal,2.6);
        stroke(back,hub,metal,3.5);
        const dx=p[0]-back[0],dy=p[1]-back[1],len=Math.hypot(dx,dy)/width;
        if(len>=16){
          const a=Math.atan2(dy,dx);
          const mid=add(back,mul(sub(p,back),.66));
          const stem=add(back,mul(sub(p,back),.25));
          shapes?.push([stem,mid]);
          stroke(stem,mid,gold,2.5);
          for(const sign of [-1,1]){
            const pt=[mid[0]-width*10*Math.cos(a+.55*sign),mid[1]-width*10*Math.sin(a+.55*sign),mid[2]];
            stroke(pt,mid,gold,2.8);
          }
        }
        // Keep the orientation legend off the grasp site and away from the status badge.
        if(labels&&!section&&p[0]>=0&&p[1]>=0&&p[0]<c.w&&p[1]<c.h){
          const margin=82*width;
          const x=p[0]<c.w/2?c.w-margin:margin;
          const y=p[1]<c.h/2?20*width:c.h-20*width;
          const angle=Math.atan2(dy,dx);
          const dir=["→","↘","↓","↙","←","↖","↑","↗"][(Math.round(angle*4/Math.PI)+8)%8];
          const toward=p[2]<back[2];
          label(x,y,len<25?(toward?"⊙ 指尖朝向镜头 · Toward":"⊗ 指尖背向镜头 · Away"):
            "指尖方向 · Tips  "+dir);
        }
      }
      for(const jaw of guide.jaws){
        const tip=pixel(jaw.tip);
        if(tip[2]<=.01)continue;
        g.globalAlpha=occluded(c,tip)?.58:1;
        disk(g,tip[0],tip[1],4.4*width,ink);
        disk(g,tip[0],tip[1],3.1*width,gold);
        g.globalAlpha=1;
      }
    }
    disk(g,p[0],p[1],7*width,ink);disk(g,p[0],p[1],5.7*width,gold);
    disk(g,p[0],p[1],2.4*width,ink);
    g.restore();
    return shapes;
  }
  function paint(name,c,t,groups){
    const canvas=layers[name],big=name===active;
    if(canvas.width!==c.w||canvas.height!==c.h){canvas.width=c.w;canvas.height=c.h}
    const g=canvas.getContext("2d");
    g.clearRect(0,0,c.w,c.h);
    const pixel=p=>project(c,p);
    if(big&&pref.dots){
      for(let i=0;i<points.length;i+=3){
        const p=pixel(points.subarray(i,i+3));
        if(p[2]>.01&&p[0]>=0&&p[1]>=0&&p[0]<c.w&&p[1]<c.h){
          disk(g,p[0],p[1],3,occluded(c,p)?"#38dfac55":"#38dfacc9");
          highlighted.push([p[0],p[1],i]);
        }
      }
    }
    if(big&&pref.path&&!ghost){
      for(const path of t.routes){
        let a;
        for(const xyz of path){
          const b=pixel(xyz);line(g,c,a,b,"#3debc4",2);a=b;
        }
      }
    }
    if(pref.render==="off")return;
    const p=pixel(t.point);
    const outside=p[2]<.01||p[0]<0||p[0]>c.w||p[1]<0||p[1]>c.h;
    if(outside){
      const dx=(p[0]-c.w/2)*Math.sign(p[2]),dy=(p[1]-c.h/2)*Math.sign(p[2]);
      const f=Math.max(Math.abs(dx)/(c.w/2-18),Math.abs(dy)/(c.h/2-18));
      if(f>0&&isFinite(f)){
        const end=[c.w/2+dx/f,c.h/2+dy/f,.01+.001];
        arrow(g,c,[end[0]-.1*dx/f,end[1]-.1*dy/f,end[2]],end,gold);
      }
    }
    if(big){
      const photo=canvas.parentElement;
      const status=ghost?"solving":state.status;
      badge.hidden=false;
      const label=(!ghost && collisionLabel(state))||statusLabels[status]||statusLabels.failed;
      if(badge.dataset.label!==label){
        badge.dataset.label=label;
        setBi(badge,label);
      }
      badge.style.color=status==="ok"?"#56efbf":status==="timeout"?"#ff993d":
        ["endpoint_collision","collision","bound","invalid_start","no_ik","failed","review_failed"].includes(status)?"#ff887a":gold;
      const x=outside?photo.clientWidth/2:photo.clientWidth*p[0]/c.w;
      badge.style.left=photo.offsetLeft+Math.max(100,Math.min(photo.clientWidth-100,x))+"px";
      badge.style.top=photo.offsetTop+(outside?10:p[1]>c.h/2?6:Math.max(0,photo.clientHeight-badge.offsetHeight-6))+"px";
    }
    if(p[2]<=.01)return;
    drawTool(g,c,pixel,t,groups,big,canvas.clientWidth?c.w/canvas.clientWidth:1);
    if(!big||!pref.rings||!editing())return;
    const pivot=state.pivot==="tcp"?t.tcp:t.point;
    for(let i=0;i<3;i++){
      const u=column(t.rotation,(i+1)%3),v=column(t.rotation,(i+2)%3);
      let prev;
      for(let j=0;j<=80;j++){
        const a=j*Math.PI/40;
        const q=pixel(add(pivot,add(mul(u,.055*Math.cos(a)),mul(v,.055*Math.sin(a)))));
        line(g,c,prev,q,["#ff587a","#68e9a6","#53baff"][i]);
        if(q[2]>.01)ringHandles.push({i,a,q});
        prev=q;
      }
    }
  }
  if (!Number.isInteger(pref.mm) || pref.mm<1 || pref.mm>10) pref.mm=2;
  const widthControl=el(row,"label","sliceWidth",bi("厚度|Thickness"));
  const widthInput=el(widthControl,"select","sliceMM");
  widthInput.title="剖面总厚度 · Total slice thickness";
  for(let i=1;i<=10;i++) widthInput.add(new Option(i+" mm",i));
  widthInput.value=pref.mm;
  widthInput.onchange=()=>toggle("mm",Number(widthInput.value));
  const legend=el(row,"div","sliceKey");
  legend.innerHTML='<span>'+bi('当前夹指|Actual')+'</span><span>'+bi('目标夹指|Target')+'</span>';
  legend.title="青色为环境，较淡的点为不确定观测或历史数据 · Faded points indicate uncertainty or older depth";
  info.prepend(legend);info.append(widthControl);
  const url=URL.createObjectURL(new Blob([config.sectionWorker],{type:"text/javascript"}));
  const worker=new Worker(url);
  URL.revokeObjectURL(url);
  lifecycle.signal.addEventListener("abort",()=>worker.terminate(),{once:true});
  let epoch=0,revision=0,busy=false,requested="",packet=null,pending=false,sectionData=null;
  let lastBox="",actual={},visibility={},visibleSerial=-1;
  // The camera's local X axis points to image right in base coordinates.
  // Project onto the table, retaining a metric, right-handed overhead view.
  function headRightYaw(t,previous){
    return t && Math.hypot(t[0],t[4])>1e-6 ? Math.atan2(t[4],t[0]) : previous;
  }
  let topYaw=-Math.PI/2; // Base +X up, -Y right until the first head frame.
  function clearVolume(){
    topYaw=-Math.PI/2;mapCenter=null;mapZoom=1;pan=null;locateMeasured=false;
    epoch++;revision++;requested="";
    sectionData=packet=null;actual={};visibility={};visibleSerial=-1;
    pending=false;
  }
  function cutPose(t){
    if(profileDrag)return {...profileDrag.view.pose,thickness:pref.mm};
    const center=t.point;
    if(mode()==="top")return {center,yaw:topYaw,thickness:pref.mm};
    const dir=column(t.rotation,0);
    const yaw=Math.hypot(dir[0],dir[1])>.001?Math.atan2(dir[1],dir[0]):state.goal[4]*Math.PI/180;
    return {center,yaw,thickness:pref.mm};
  }
  function requestCut(t){
    if(!t||(!packet&&!sectionData&&!busy))return;
    const pose=cutPose(t);
    pose.mode=pref.open?mode():"closed";
    pose.side=state.side;pose.follow=following();pose.table=t.height;
    pose.eyes=pref.eyes;pose.rgb=pref.rgb;
    pose.maxCm=pose.mode==="top" && pref.maxCm<=80 ? pref.maxCm : null;
    if(pose.mode==="top"){
      const canvas=slices[0].canvas;
      pose.viewport=mapView(canvas.clientWidth||1,canvas.clientHeight||1,pose.yaw,t.workArea);
      const box=JSON.stringify(pose.viewport);
      if(box!==lastBox){lastBox=box;pending=true}
    }
    const targetAxes=pose.mode!=="top" && !pose.follow;
    const k=[pose.mode,pose.side,pose.follow,pose.table,pref.mm,
      ...(targetAxes?pose.center:[]),targetAxes?pose.yaw:null].join(",");
    if(k!==requested){revision++;requested=k;pending=true}
    if(busy||(!packet&&!pending))return;
    busy=true;pending=false;
    // Keep the existing raster alive when starting a drag in "Current" mode.
    // The worker should use the exact center and axes captured on pointerdown.
    if(profileDrag && pose.mode!=="top")pose.follow=false;
    worker.postMessage({...pose,packet,epoch,revision},packet?[packet]:[]);
    packet=null;
  }
  function volume(buffer){
    packet=buffer;requestCut(ghost||state?.cameraEdit);
  }
  worker.onmessage=({data})=>{
    busy=false;
    if(epoch===data.epoch){
      if(data.jaws)actual=data.jaws;
      if(data.depth){visibility=data.depth;visibleSerial=data.serial}
      if(revision===data.revision){
        sectionData=data;
        if(locateMeasured && mode()==="top" && following() && data.pose && data.planes?.length){
          mapCenter=data.pose.center.slice(0,2);
          locateMeasured=false;
        }
      }
      queue();
    }
    requestCut(ghost||state?.cameraEdit);
  };
  function drawActual(g,xy){
    const side=state.side==="left"?"_L_":"_R_";
    g.save();g.lineJoin="round";
    for(const [name,pts] of Object.entries(actual)){
      if(!name.includes(side))continue;
      const poly=hull(pts.map(xy));
      if(poly.length<3)continue;
      g.beginPath();
      for(const [x,y] of poly)g.lineTo(x,y);
      g.closePath();
      g.strokeStyle="#152331";g.lineWidth=3.2;g.stroke();
      g.strokeStyle="#f8fcff";g.lineWidth=1.55;g.stroke();
    }
    g.restore();
  }
  // Metres, with the same pixels/metre on both axes. Fit the work surface
  // and the tool at 1x, independent of which camera saw points this frame.
  function profileView(w,h,graspZ,zoom){
    const above=Math.max(.096,.018-graspZ);
    const below=Math.max(.064,graspZ+.018);
    const fit=Math.min(w/.285,h/(above+below));
    const scale=fit*zoom;
    const cy=Math.max(above*fit,Math.min(.60*h,h-below*fit));
    // A manual zoom returns the grasp to the working area of the canvas.
    const center=zoom===1?cy:cy+(.60*h-cy)*Math.min(1,zoom-1);
    return {cx:w/2,cy:center,scale};
  }
  function scatter(g,index,cx,scale,p,xy,w,h,u,v){
    let n=0,total=0;
    const r=Math.max(1.05,Math.min(2.5,.00066*scale));
    function dotAt(along,z,alpha,rgb){
      if(!(alpha>0))return;
      total++;
      const x=cx+scale*along, y=xy([p[0],p[1],z])[1];
      if(x<0||x>=w||y<0||y>=h)return;
      g.globalAlpha=alpha;
      disk(g,x,y,r,rgb==null?"#42dbb8":"#"+rgb.toString(16).padStart(6,"0"));n++;
    }
    if(sectionData?.revision===revision){
      const pts=sectionData.rows[index];
      const step=sectionData.rowStride;
      for(let i=0;i<pts.length;i+=step)dotAt(pts[i],pts[i+1],pts[i+2],step===4?pts[i+3]:null);
    }else if(!state.vision.fused){
      // Legacy snapshots: independent single-frame camera samples.
      for(const name of eyes){
        const c=optics[name];
        if(!c?.xyz)continue;
        for(let i=0;i<c.count;i+=3){
          const x=c.xyz[i]-p[0],y=c.xyz[i+1]-p[1];
          if(Math.abs(y*u-x*v)<=pref.mm*.0005)dotAt(x*u+y*v,c.xyz[i+2],.87);
        }
      }
    }
    g.globalAlpha=1;
    return {n,total};
  }
  function drawPlane(g,slice,plane,cx,baseY,scale){
    if(!plane)return 0;
    const raster=slice.raster??=document.createElement("canvas");
    if(slice.lastPlane!==plane){
      if(raster.width!==plane.w)raster.width=plane.w;
      if(raster.height!==plane.h)raster.height=plane.h;
      raster.getContext("2d").putImageData(new ImageData(plane.pixels,plane.w,plane.h),0,0);
      slice.lastPlane=plane;
    }
    const px=scale*plane.pitch/1000;
    g.drawImage(raster,cx-plane.w*px/2,baseY-plane.hi*px,plane.w*px,plane.h*px);
    return plane.count;
  }
  function section(slice,t,groups){
    const {canvas:plot,index,tip}=slice;
    const w=plot.clientWidth,h=plot.clientHeight,dpr=devicePixelRatio;
    if(!w||!h){slice.view=null;return}
    if(plot.width!==Math.round(w*dpr)||plot.height!==Math.round(h*dpr)){
      plot.width=Math.round(w*dpr);plot.height=Math.round(h*dpr);
    }
    const g=plot.getContext("2d");
    g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);
    const follow=following(), topView=mode()==="top";
    // Keep the jaw overlays on the raster's exact axes while a new head frame projects.
    const rasterPose=refPose();
    const pose=profileDrag?.view.pose ?? (follow || (topView && rasterPose) ? rasterPose : cutPose(t));
    if(!pose){
      slice.view=null;tip.textContent="";
      g.fillStyle="#91abc3";g.font="12px system-ui";
      g.fillText("等待当前夹爪反馈 · Waiting for hand pose",10,21);
      return;
    }
    const {center:p,yaw}=pose;
    const angle=yaw+index*Math.PI/2,u=Math.cos(angle),v=Math.sin(angle);
    const map=topView && mapView(w,h,yaw,t.workArea);
    const {cx,cy,scale}=topView?
      {cx:w/2,cy:h/2,scale:map.scale}:profileView(w,h,p[2]-t.height,pref.zoom);
    const origin=topView?map.center:p;
    const xy=q=>[cx+scale*((q[0]-origin[0])*u+(q[1]-origin[1])*v),
      cy-scale*(topView?(q[1]-origin[1])*u-(q[0]-origin[0])*v:q[2]-p[2]),1];
    slice.view={pose,center:origin,scale,u,v,follow,top:topView,mode:mode(),revision:state.revision,handle:xy(t.point)};
    const [ax,ay]=xy(topView && !follow?t.point:p);
    const desk=cy+scale*(p[2]-t.height);
    const step=scale>3100 ? .01 : scale>1550 ? .02 : scale>475 ? .05 : scale>190 ? .1 : .25;
    const text=Math.round(step*100)+" cm / 格 · div";
    if(tip.textContent!==text)tip.textContent=text;
    g.fillStyle="#8f9fb52a";
    const [gx,gy]=topView?xy([0,0,0]):[ax,ay];
    for(let x=gx%(step*scale);x<w;x+=step*scale)g.fillRect(x,0,1,h);
    for(let y=gy%(step*scale);y<h;y+=step*scale)g.fillRect(0,y,w,1);
    if(!topView){
      g.fillStyle="#91abc318";g.fillRect(0,desk,w,Math.max(0,h-desk));
      g.fillStyle="#91abc3";g.font="11px system-ui";g.fillRect(0,desk,w,1.4);
      if(desk<h&&desk>0)g.fillText("桌面 Table",8,desk+20<h?desk+15:Math.max(13,desk-7));
    }
    let n=0,total=0;
    if(mode()==="slice")({n,total}=scatter(g,index,cx,scale,p,xy,w,h,u,v));
    else if(refPose()){
      const plane=sectionData.planes[index];
      const [left,base]=topView?xy(plane.origin):[cx,cy+p[2]*scale];
      n=drawPlane(g,slice,plane,left,base,scale);
    }
    g.save();g.strokeStyle=follow?"#ffffff91":"#ffda6099";g.setLineDash([4,4]);
    g.beginPath();g.moveTo(ax,topView?0:cy);g.lineTo(ax,topView?h:desk);
    if(topView){g.moveTo(0,ay);g.lineTo(w,ay)}
    g.stroke();g.restore();
    drawActual(g,xy);
    const anchor=t.anchor&&t.anchor.kind!=="plane"?t.anchor.point:null;
    if(anchor&&!topView){
      const [x,y]=xy(anchor);disk(g,x,y,3,"#fff");
      g.setLineDash([3,4]);g.strokeStyle="#ffffff85";g.beginPath();g.moveTo(0,y);g.lineTo(w,y);g.stroke();g.setLineDash([]);
    }
    slice.view.shapes=drawTool(g,{},xy,t,groups,false,1,true);
    if(follow){
      g.beginPath();g.arc(ax,ay,8,0,Math.PI*2);
      g.lineWidth=1.5;g.strokeStyle="#fff";g.stroke();
    }
    g.font="11px system-ui";
    if(!n){
      const hint=state.vision.fused && !pref.eyes ? "请选择相机 · Select a camera" : total ? (pref.zoom>1 ? "切片在视野外 · Reset to 1×" : "切片在视野外 · Outside view")
        : state.vision.fused && sectionData?.revision!==revision ? "更新中 · Updating" : "无可见深度点 · No samples";
      g.fillStyle="#91abc3";g.fillText(hint,8,17);
    }
    if(profileDrag?.plot===plot || plot.style.cursor==="grab"){
      const [x,y]=slice.view.handle;
      g.beginPath();g.arc(x,y,12,0,Math.PI*2);
      g.lineWidth=2;g.strokeStyle=gold;g.stroke();
    }
    if(profileDrag?.plot===plot && profileDrag.move){
      const {right,up}=profileDrag.move;
      const label=(right<0?"← ":"→ ")+Math.abs(right)+"   "+(up<0?"↓ ":"↑ ")+Math.abs(up)+" mm";
      const [x,y]=slice.view.handle;
      const width=g.measureText(label).width+14;
      const left=Math.max(1,Math.min(w-width,x+13)),bottom=Math.max(20,Math.min(h,y-9));
      g.fillStyle="#101c2dee";g.fillRect(left,bottom-20,width,20);
      g.fillStyle=gold;g.fillText(label,left+7,bottom-6);
    }
  }
  function readout(t,groups){
    let low=Infinity;
    for(const group of groups)if(group.jaw)for(const q of group.pts)low=Math.min(low,q[2]);
    const a=t.anchor&&t.anchor.kind!=="plane"?t.anchor.point:null;
    const value=(label,z)=>'<div>'+bi(label)+'<output>'+(Number.isFinite(z)?(100*z).toFixed(1)+" cm":"—")+'</output></div>';
    const follow=following(),center=follow?refPose()?.center:t.point;
    if(follow){
      low=Infinity;
      for(const [name,pts] of Object.entries(actual)){
        if(name.includes(state.side==="left"?"_L_":"_R_"))
          for(const q of pts)low=Math.min(low,q[2]);
      }
    }
    const html=value("抓取点离桌|Grasp Z",center?.[2]-t.height)+value("相对选点|ΔZ pick",a?center?.[2]-a[2]:NaN)+value("指尖最低|Min tip",low-t.height);
    if(values.dataset.row!==html){values.innerHTML=html;values.dataset.row=html}
  }
  function queue(){
    if(frameId)return;
    frameId=requestAnimationFrame(()=>{
      frameId=0;
      if(!state?.cameraEdit||profile.hidden)return;
      const t=ghost||state.cameraEdit,groups=outline(t);
      ringHandles=[];highlighted=[];
      if(!active||!optics[active]||pref.render==="off")badge.hidden=true;
      for(const name of eyes){
        const c=optics[name];
        if(!c){layers[name].width=1;continue}
        if(pref.render!=="off"||pref.open||pref.dots)depth(c);
        paint(name,c,t,groups);
      }
      requestCut(t);
      readout(t,groups);
      if(pref.open)for(const s of slices)if(!s.wrap.hidden)section(s,t,groups);
    });
  }
  function geometry(msg){
    if(msg.parts)parts=msg.parts;
    if("points" in msg)points=unpack(msg.points,Float32Array);
    queue();
  }
  function frame(name,msg){
    const c=msg.optics?.[name],prev=optics[name];
    if(c){
      c.name=name;c.serial=msg.serial;optics[name]=c;
      if(name==="head"){
        const yaw=headRightYaw(c.t,topYaw);
        // Reproject even a frozen depth frame, without blanking the previous view.
        if(yaw!==topYaw && mode()==="top" && pref.open)pending=true;
        topYaw=yaw;
      }
      if(name===active&&(c.w!==prev?.w||c.h!==prev?.h))size();
    }else delete optics[name];
    queue();
  }
  function shortcut(e){
    if((pan||profileDrag) && e.key==="Escape"){cancelProfile();return true}
    if(!state||!editing()||e.target.closest("input,textarea,select,[contenteditable=true]")||host.querySelector("dialog[open]"))return false;
    if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==="z"){
      const k=e.shiftKey?"redo":"undo";
      if(!controls[k].disabled)action("history",k);
      return true;
    }
    if(!active||e.metaKey||e.ctrlKey||e.altKey)return false;
    if(e.code==="BracketLeft"||e.code==="BracketRight"){
      shift("tool",e.code==="BracketRight"?.005:-.005);return true;
    }
    return false;
  }
  function begin(e,name,photo){
    const c=optics[name];
    if(name!==active||!c||!editing()||e.button!==0||drag||profileDrag)return;
    e.preventDefault();e.stopPropagation();
    const rect=photo.getBoundingClientRect(),x=e.clientX,y=e.clientY;
    const u=(x-rect.left)*c.w/rect.width,v=(y-rect.top)*c.h/rect.height;
    const target=state.cameraEdit;
    const distance=q=>Math.hypot(q[0]-u,q[1]-v)*rect.width/c.w;
    const nearest=(items,max)=>items.reduce((best,q)=>distance(q.q||q)<max?
      (max=distance(q.q||q),q):best,null);
    const center=project(c,target.point),grab=distance(center)<(pref.rings?7:17)&&center[2]>0;
    const ring=grab?null:nearest(ringHandles,10),dotHit=grab||ring?null:nearest(highlighted,7);
    drag={c,u,v,x,y,target,revision:state.revision,side:state.side,id:e.pointerId,scale:c.w/rect.width,grab,ring,handles:ringHandles,
      hit:dotHit?Array.from(points.subarray(dotHit[2],dotHit[2]+3)):null};
    photo.setPointerCapture(e.pointerId);
  }
  function move(e){
    const d=drag;
    if(!d||e.pointerId!==d.id)return;
    const dx=e.clientX-d.x,dy=e.clientY-d.y;
    if(!d.moved&&Math.hypot(dx,dy)<3)return;
    // In rotation mode a near miss should not translate the goal instead.
    if(pref.rings && !d.ring && !d.grab && pref.render!=="off"){
      d.moved=true;d.missed=true;return;
    }
    d.moved=true;
    const u=d.u+dx*d.scale,v=d.v+dy*d.scale,t=d.target;
    if(d.ring){
      const a=d.ring;
      // Project onto the nearest arc segment for sub-sample rotation angles.
      // An almost edge-on circle has two nearby arcs. Prefer continuity
      // over snapping through half a revolution when the cursor crosses it.
      const last=d.angle??a.a;
      let previous,angle=last,best=Infinity;
      for(const r of d.handles){
        if(r.i!==a.i)continue;
        if(previous && r.a-previous.a<.1){
          const ex=r.q[0]-previous.q[0],ey=r.q[1]-previous.q[1];
          const x=u-previous.q[0],y=v-previous.q[1];
          const part=Math.max(0,Math.min(1,(x*ex+y*ey)/(ex*ex+ey*ey||1)));
          const delta=previous.a+part*(r.a-previous.a)-last;
          const step=Math.atan2(Math.sin(delta),Math.cos(delta));
          const dist=Math.hypot(x-part*ex,y-part*ey,step*14*d.scale);
          if(dist<best){best=dist;angle=last+step}
        }
        previous=r;
      }
      d.angle=angle;
      const rotation=turn(t.rotation,a.i,angle-a.a);
      const offset=mul(column(rotation,0),state.offset/1000);
      ghost={...t,rotation,...(state.pivot==="tcp"?{point:add(t.tcp,offset)}:{tcp:sub(t.point,offset)})};
    }else{
      const a=fixedHeight(d.c,d.u,d.v,t.point[2]),b=fixedHeight(d.c,u,v,t.point[2]);
      if(!a||!b){ghost=null;queue();return}
      const delta=sub(b,a);
      ghost={...t,tcp:add(t.tcp,delta),point:add(t.point,delta)};
    }
    queue();
  }
  function end(e){
    const d=drag;
    if(!d||d.id!==e.pointerId)return;
    drag=null;
    if(e.type!=="pointerup"||!editing()){ghost=null;queue();return}
    if(d.moved){
      if(d.missed){toast("拖动黄点平移，拖动圆环旋转|Drag center to move or ring to rotate");return}
      if(!ghost){toast("该视角无法在当前高度平移|Cannot drag on this plane");return}
      if(d.ring)commitGhost("ring",quaternion(ghost.rotation));
      else commitGhost("plane",ghost.point.slice(0,2));
    }else if(d.hit)action("sample",d.hit);
    else if(!d.ring)action("surface",[active,d.c.serial,d.u/d.c.w,d.v/d.c.h]);
  }
  for(const name of eyes){
    const tile=get("tile"+name),photo=tile.querySelector(".photo");
    const canvas=layers[name]=el(photo,"canvas","layer-"+name);
    canvas.className="camOverlay";canvas.hidden=true;
    tile.addEventListener("click",e=>{
      if(!state||feedRail.hidden||lab||state.page!=="workspace"||!get("program").hidden)return;
      e.stopImmediatePropagation();e.preventDefault();
      if(active!==name)choice(name);
    },true);
    photo.addEventListener("pointerdown",e=>begin(e,name,photo));
    photo.addEventListener("pointermove",move);
    for(const type of ["pointerup","pointercancel","lostpointercapture"])photo.addEventListener(type,end);
    photo.addEventListener("wheel",e=>{
      if(name!==active||!editing()||e.ctrlKey||drag)return;
      e.preventDefault();e.stopPropagation();
      if(e.timeStamp-lastTime>180||wheel*e.deltaY<0)wheel=0;
      lastTime=e.timeStamp;
      wheel+=e.deltaMode?Math.sign(e.deltaY)*80:Math.max(-80,Math.min(80,e.deltaY||e.deltaX));
      if(Math.abs(wheel)>=60){
        shift("z",-Math.sign(wheel)*(e.shiftKey?.001:.005));wheel=0;
      }
    },{passive:false});
  }
  return {sync,frame,geometry,shortcut,volume};
})();
