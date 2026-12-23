// Per-camera millimetre voxels. Words 0..3 are XYZ and signed weight,
// then RGB + eye as four bytes, then the capture index into meta.captureNs.
// Four-word archives still render with the original palette.
let points, serial, hand, words;
function selected(p,i,options){
  return options.words!==7 || ((options.eyes??7) & (1 << (p[i+5]>>>8)));
}
function color(p,i,z,options){
  if(options.rgb && options.words===7)
    return ((p[i+4]&255)<<16) | (p[i+4]&0xff00) | (p[i+5]&255);
  const f=Math.max(0,Math.min(1,(z-6)/160));
  return (Math.round(54+104*f*f)<<16) | (Math.round(221-62*f)<<8) | Math.round(178+77*f);
}
function cut(points, center, yaw, thickness, options={}) {
  const half = thickness * .0005, cos = Math.cos(yaw), sin = Math.sin(yaw);
  const rows = [[], []];
  for (let i=0; i<points.length; i+=options.words||4) {
    if(!selected(points,i,options))continue;
    const dx=points[i]*.0001-center[0], dy=points[i+1]*.0001-center[1];
    const along=dx*cos+dy*sin, across=dy*cos-dx*sin;
    if(Math.min(Math.abs(across),Math.abs(along))>half)continue;
    const z=points[i+2]*.0001, alpha=Math.abs(points[i+3])*.0001;
    const rgb=options.words===7?color(points,i,(z-options.table)*1000,options):null;
    if(Math.abs(across)<=half){
      rows[0].push(along,z,alpha);
      if(rgb!==null)rows[0].push(rgb);
    }
    if(Math.abs(along)<=half){
      rows[1].push(across,z,alpha);
      if(rgb!==null)rows[1].push(rgb);
    }
  }
  return rows.map(row=>new Float32Array(row));
}
self.onmessage = ({data}) => {
  const {packet,center,yaw,thickness,epoch,revision}=data;
  let jaws,depth;
  const transfers=[];
  if (packet) {
    const size = new DataView(packet).getUint32(0,true);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(packet,4,size)));
    serial=meta.serial;
    jaws=meta.jaws;
    hand=meta.hand;
    words=meta.words===7?7:4;
    points=new Int16Array(packet,4+size,meta.count*words);
    let at=4+size+points.byteLength;
    depth={};
    for (const [name,[h,w]] of Object.entries(meta.depth)) {
      const z=new Uint16Array(packet,at,h*w);
      // Transfer a compact copy without retaining the other cameras' buffers.
      depth[name]={w,z:z.slice()};
      at+=z.byteLength;
      transfers.push(depth[name].z.buffer);
    }
  }
  const measured = hand?.side === data.side ? hand : null;
  // In top view the hand supplies only the center. Both pivots use head-camera axes.
  let pose = {center,yaw};
  if (data.follow) {
    pose = measured && (data.mode==="top" ? {center:measured.point,yaw} : handPose(measured));
  }
  const options={...data,words};
  let rows=[], planes=[];
  if (pose && points && data.mode !== "closed") {
    if (data.mode === "slice") {
      rows=cut(points,pose.center,pose.yaw,thickness,options);
      transfers.push(...rows.map(a=>a.buffer));
    } else {
      planes=project(points,pose.center,pose.yaw,data.table,data.mode==="top",options);
      transfers.push(...planes.map(p=>p.pixels.buffer));
    }
  }
  self.postMessage({rows,rowStride:words===7?4:3,planes,pose,depth,jaws,serial,epoch,revision},transfers);
};

// In a vertical grasp the horizontal approach vector vanishes. Use the
// measured jaw direction instead of magnifying tiny feedback fluctuations.
function handPose({point,rotation:r}) {
  const yaw=Math.hypot(r[0][0],r[1][0])>.02
    ? Math.atan2(r[1][0],r[0][0]) : Math.atan2(-r[0][1],r[1][1]);
  return {center:point,yaw};
}

// Orthographic splats, at 1 mm per texel in detail views. Always project a complete current
// observation, never the two seconds of old poses retained for slices.
function project(points,center,yaw,table,top,options={}){
  const cos=Math.cos(yaw),sin=Math.sin(yaw);
  // The view and the hand are independent. Raster only the visible rectangle.
  const viewport=top && options.viewport;
  const origin=viewport ? viewport.center : center;
  const pitch=viewport ? viewport.pitch : 1;
  const w=viewport ? viewport.w : 380;
  const lo=top ? -(viewport ? viewport.h/2 : 190) : Math.floor(Math.min(table,center[2]-.09)*1000)-15;
  const hi=top ? -lo : Math.ceil(Math.max(table+.1,center[2]+.16)*1000);
  const h=hi-lo;
  const planes=Array.from({length:top?1:2},()=>({
    w,h,hi,origin,pitch,pixels:new Uint8ClampedArray(w*h*4),count:0
  }));
  if(top)return overheadPlane(points,planes[0],yaw,table,options);
  // A two-texel footprint keeps sparse head-camera returns visible when
  // downscaled. The slice, sensor picks, and stored cloud stay unchanged.
  function stamp(plane,x,y,z,alpha,rgb){
    const u=Math.round(x/pitch+w/2),v=Math.round(hi-y/pitch);
    if(u<0||u>w||v<0||v>h)return;
    pixel(plane,u-1,v-1,z,alpha,rgb);
    pixel(plane,u,v-1,z,alpha,rgb);
    pixel(plane,u-1,v,z,alpha,rgb);
    pixel(plane,u,v,z,alpha,rgb);
    plane.count++;
  }
  function pixel(plane,u,v,z,alpha,rgb){
    if(u<0||u>=w||v<0||v>=h)return;
    const at=v*w+u,k=at*4,p=plane.pixels;
    if(p[k+3]>=alpha)return;
    p[k]=rgb>>>16; p[k+1]=(rgb>>>8)&255; p[k+2]=rgb&255;
    p[k+3]=alpha;
  }
  const useRGB=options.rgb && options.words===7;
  for(let i=0;i<points.length;i+=options.words||4){
    if(points[i+3]<=0 || !selected(points,i,options))continue;
    const x=points[i]*.1-center[0]*1000,y=points[i+1]*.1-center[1]*1000;
    if(x*x+y*y>190*190)continue;
    const z=points[i+2]*.1,above=z-table*1000;
    const u=x*cos+y*sin,v=y*cos-x*sin;
    const rgb=color(points,i,above,options);
    const alpha=(!useRGB && above<4?86:245)*Math.min(1,points[i+3]/7300);
    stamp(planes[0],u,z,above,alpha,rgb);
    stamp(planes[1],v,z,above,alpha,rgb);
  }
  return planes;
}

// Packed RGBA matches the little-endian RGB/eye words in the camera packet.
// Compare the original quantized height before expanding a return to 2x2.
function overheadPlane(points,plane,yaw,table,options){
  const {origin,w,h,pitch,pixels}=plane;
  const length=w*h;
  if(!heights || heights.length!==length)heights=new Int16Array(length);
  const zbuf=heights;
  zbuf.fill(-32768);
  const rgba=new Uint32Array(pixels.buffer);
  const stride=options.words||4,eyes=options.eyes??7,rgb=options.rgb && stride===7;
  const desk=table*10000,ceiling=options.maxCm==null?Infinity:Math.round(desk)+options.maxCm*100;
  const c=Math.cos(yaw)*.1/pitch,s=Math.sin(yaw)*.1/pitch;
  const ox=origin[0]*10000,oy=origin[1]*10000;
  let count=0;
  for(let i=0;i<points.length;i+=stride){
    const z=points[i+2],weight=points[i+3];
    if(weight<=0 || z>ceiling || (stride===7 && !(eyes & (1<<(points[i+5]>>>8)))))continue;
    const x=points[i]-ox,y=points[i+1]-oy;
    const u=Math.round(w/2+x*c+y*s),v=Math.round(h/2+x*s-y*c);
    if(u<0 || u>w || v<0 || v>h)continue;
    count++;
    const at=v*w+u;
    if(u>0 && u<w && v>0 && v<h &&
       z<=zbuf[at] && z<=zbuf[at-1] && z<=zbuf[at-w] && z<=zbuf[at-w-1])continue;
    const above=(z-desk)*.1;
    let word;
    if(rgb)word=(points[i+4]&65535)|((points[i+5]&255)<<16);
    else{
      const col=color(points,i,above,options);
      word=(col>>>16)|(col&65280)|((col&255)<<16);
    }
    word|=Math.round((!rgb && above<4?28:245)*Math.min(1,weight/7300))<<24;
    if(u && v && z>zbuf[at-w-1]){zbuf[at-w-1]=z;rgba[at-w-1]=word}
    if(u<w && v && z>zbuf[at-w]){zbuf[at-w]=z;rgba[at-w]=word}
    if(u && v<h && z>zbuf[at-1]){zbuf[at-1]=z;rgba[at-1]=word}
    if(u<w && v<h && z>zbuf[at]){zbuf[at]=z;rgba[at]=word}
  }
  plane.count=count;
  return [plane];
}
let heights;
