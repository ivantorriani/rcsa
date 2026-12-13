#!/usr/bin/env python3
"""Turn realtime.json into one standalone HTML page you can send to someone.

The page plays the source clip in the top right and builds the 3D field beside
it, in step, so you watch the boxes appear as the rig drives rather than being
handed a finished scene. **The video is the clock**: box positions, the 2D
detection overlay and the timeline all read `video.currentTime`, so nothing can
drift out of sync with what you are watching, whatever the browser does with
playback speed or dropped frames.

That sync is the point of the page. A static 3D scene proves the geometry
closes; it does not show that it closes *as the footage arrives*, which is the
claim actually worth making.

`viewer.py` uses Plotly, for a good reason it states itself: the output is a
single file that opens in a browser with orbit and zoom already working and can
be sent to someone who has none of this installed. That reasoning still holds.
What does not hold is the size. Plotly.js inlined is about 3.5 MB, so
`docs/demo/cabbage_cam3_boxes.html` is 5.0 MB for 97 boxes. Fine for a point
cloud, absurd for fourteen cuboids.

So this writes raw WebGL2: one cube buffer, one instance buffer, a vertex shader
and a fragment shader. No library, nothing fetched. The clip is base64'd into
the page as well, which is most of the file size and still leaves it well under
the existing demos -- and it works with the network off, which is the property
that actually mattered.

The look is lifted from Tesla's occupancy visualiser -- the v13/v14 one, not the
v15 "Reality View" that went round in November. Worth keeping those apart,
because they have opposite compute profiles: the occupancy view is a single
feed-forward pass at roughly 10 ms rendered as instanced cubes, while Reality
View is a ~1-billion-parameter video diffusion model that Tesla runs on a
fraction of a three-TRIP budget and which Musk has said is latency-constrained.
The cheap one is the one worth copying, and what makes it read as convincing is
not resolution:

  - uniform instanced boxes, one accent colour, flat and unlit
  - opacity carrying confidence rather than everything drawn as fact. Tesla's
    own patent (US20250282344A1) renders voxels transparent or opaque by the
    sign of a signed-distance value; the analogue here is sighting count, so a
    plant seen 3 times looks less certain than one seen 8 times
  - a ground grid, because a box floating in black has no scale
  - fade with distance so the coarse far field dissolves instead of looking wrong
  - the scene building up over time rather than appearing complete
  - render rate decoupled from perception rate: 60 fps of smooth camera over
    5 Hz of detections, which is why the stride is invisible

Every one of those is free. None of them is a claim about the data.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
RESULTS = REPO / "results" / "field"

ACCENT = "#ff7043"        # viewer.py's BOX_COLOR, so the two pages match
PROVISIONAL = "#6b7280"
CRF = 26                  # ~280 KB for 3 s of 640x480; 30 halves it and shows it


def encode_clip(video: Path, start_s: float, seconds: float, crf: int = CRF) -> str:
    """Cut the window out of the source clip and base64 it into the page.

    `-ss` goes before `-i` so ffmpeg seeks rather than decoding four minutes to
    throw it away. Audio is dropped; there is none worth keeping.
    """
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "clip.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{start_s:.4f}",
             "-i", str(video), "-t", f"{seconds:.4f}", "-an",
             "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)],
            check=True)
        return base64.b64encode(out.read_bytes()).decode("ascii")


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark;
    --canvas:#000; --surface:#0a0a0a; --panel:#121212;
    --line:#1e1e1e; --line-hi:#3a3a3a;
    --ink:#f5f5f5; --ink-2:#a1a1a1; --ink-3:#5c5c5c;
    --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--canvas); color:var(--ink);
         font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif; }
  #wrap { position:fixed; inset:0; display:flex; flex-direction:column; }

  /* header: identity block then a strip of readout fields, same as the
     reconstruction viewers so the two read as one tool. */
  #head { display:flex; align-items:stretch; background:var(--surface);
          border-bottom:1px solid var(--line); }
  .ident { padding:10px 16px; border-right:1px solid var(--line); min-width:232px; }
  .kicker { font-size:10px; letter-spacing:.14em; text-transform:uppercase;
            color:var(--ink-3); }
  h1 { margin:2px 0 0; font-family:var(--mono); font-size:13px; font-weight:400;
       color:var(--ink); letter-spacing:0; }
  #sub { display:flex; overflow-x:auto; }
  .stat { padding:10px 18px; border-right:1px solid var(--line); white-space:nowrap; }
  .stat .k { font-size:10px; letter-spacing:.12em; text-transform:uppercase;
             color:var(--ink-3); }
  .stat .v { font-family:var(--mono); font-size:13px; color:var(--ink);
             font-variant-numeric:tabular-nums; margin-top:2px; }
  .stat .v.warn { color:#e0a33e; }

  #stage { position:relative; flex:1; min-height:0; background:var(--canvas); }
  #c { position:absolute; inset:0; width:100%; height:100%; display:block;
       cursor:grab; }
  #c:active { cursor:grabbing; }
  #hint { position:absolute; left:14px; bottom:12px; font-size:11px;
          color:var(--ink-3); pointer-events:none; }

  /* square corners, 1px border, no shadow -- it is an instrument inset,
     not a card floating over a page. */
  #vid { position:absolute; top:14px; right:14px; width:32%; max-width:400px;
         min-width:220px; border:1px solid var(--line-hi); overflow:hidden;
         background:#000; }
  #vid video { display:block; width:100%; }
  #ov { position:absolute; inset:0; width:100%; height:100%; }
  #vlabel { position:absolute; left:0; right:0; bottom:0; padding:4px 8px;
            background:linear-gradient(transparent,rgba(0,0,0,.85));
            font-family:var(--mono); font-size:10px; color:var(--ink-2);
            display:flex; justify-content:space-between; }

  /* transport */
  #foot { padding:8px 16px; border-top:1px solid var(--line);
          background:var(--surface);
          display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  #scrub { flex:1; min-width:190px; accent-color:__ACCENT__; }
  button { background:transparent; color:var(--ink-2); border:1px solid var(--line-hi);
           border-radius:0; padding:4px 12px; font-size:12px; cursor:pointer;
           font-family:inherit; }
  button:hover { background:var(--panel); color:var(--ink); }
  #read { font-family:var(--mono); font-variant-numeric:tabular-nums;
          color:var(--ink-2); font-size:11px; min-width:215px; text-align:right; }

  /* clip selector: labelled fields, not a sentence of separators */
  #pick { display:flex; align-items:stretch; gap:0; flex-wrap:wrap;
          border-top:1px solid var(--line); background:var(--surface); }
  #pick .btns { display:flex; gap:8px; align-items:center; padding:8px 16px;
                border-right:1px solid var(--line); }
  #pickinfo { display:flex; overflow-x:auto; }
  #pickinfo .f { padding:8px 16px; border-right:1px solid var(--line);
                 white-space:nowrap; }
  #pickinfo .f .k { font-size:10px; letter-spacing:.12em; text-transform:uppercase;
                    color:var(--ink-3); }
  #pickinfo .f .v { font-family:var(--mono); font-size:12px; color:var(--ink-2);
                    font-variant-numeric:tabular-nums; margin-top:2px; }
  #pickinfo .note { padding:8px 16px; font-size:11px; color:#e0a33e;
                    max-width:40em; white-space:normal; line-height:1.35; }
  .warn { color:#e0a33e; }
</style>
<div id="wrap">
  <div id="head">
    <div class="ident"><div class="kicker">RCSA · live inference</div><h1>__CROP__</h1></div>
    <div id="sub"></div>
  </div>
  <div id="stage">
    <canvas id="c"></canvas>
    <div id="hint">drag to orbit · scroll to zoom</div>
    <div id="vid">
      <video id="v" muted playsinline autoplay loop></video>
      <canvas id="ov"></canvas>
      <div id="vlabel"><span>nadir camera</span><span id="vstate"></span></div>
    </div>
  </div>
  <div id="foot">
    <button id="play">Pause</button>
    <button id="restart">Restart</button>
    <input id="scrub" type="range" min="0" max="1" value="0" step="1">
    <span id="read"></span>
  </div>
  <div id="pick"><div class="btns"></div></div>
</div>
<script>
const SCENES = __DATA__;
let SI = 0;
let D = SCENES[0];
</script>
<script>
// ---------------------------------------------------------------- tiny matrix
function perspective(f, a, n, q){const t=1/Math.tan(f/2);return new Float32Array(
  [t/a,0,0,0, 0,t,0,0, 0,0,(q+n)/(n-q),-1, 0,0,2*q*n/(n-q),0]);}
function lookAt(e,c,u){
  const s=(p,q)=>[p[0]-q[0],p[1]-q[1],p[2]-q[2]];
  const nrm=v=>{const l=Math.hypot(...v)||1;return[v[0]/l,v[1]/l,v[2]/l];};
  const crs=(p,q)=>[p[1]*q[2]-p[2]*q[1],p[2]*q[0]-p[0]*q[2],p[0]*q[1]-p[1]*q[0]];
  const z=nrm(s(e,c)), x=nrm(crs(u,z)), y=crs(z,x);
  const d=(p,q)=>p[0]*q[0]+p[1]*q[1]+p[2]*q[2];
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
                           -d(x,e),-d(y,e),-d(z,e),1]);}
function mul(a,b){const o=new Float32Array(16);
  for(let i=0;i<4;i++)for(let j=0;j<4;j++){let v=0;
    for(let k=0;k<4;k++)v+=a[k*4+j]*b[i*4+k];o[i*4+j]=v;}return o;}

// ------------------------------------------------------------------ geometry
const CUBE=(()=>{const p=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],
                          [-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]];
  const f=[[0,1,2,3,0,0,-1],[5,4,7,6,0,0,1],[4,5,1,0,0,-1,0],
           [6,7,3,2,0,1,0],[7,4,0,3,-1,0,0],[5,6,2,1,1,0,0]];
  const o=[];
  for(const q of f){const a=q[0],b=q[1],c=q[2],d=q[3], n=q.slice(4);
    for(const i of [a,b,c,a,c,d]) o.push(p[i][0],p[i][1],p[i][2],n[0],n[1],n[2]);}
  return new Float32Array(o);})();

const VS=`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec3 iCtr;
layout(location=3) in vec3 iExt;
layout(location=4) in vec2 iMeta;
uniform mat4 uVP; uniform vec3 uEye;
out vec3 vNrm; out vec2 vMeta; out float vDist;
void main(){
  vec3 w = iCtr + aPos * iExt;
  gl_Position = uVP * vec4(w,1.0);
  vNrm = aNrm; vMeta = iMeta; vDist = length(w - uEye);
}`;
const FS=`#version 300 es
precision highp float;
in vec3 vNrm; in vec2 vMeta; in float vDist;
uniform vec3 uAccent; uniform vec3 uDim; uniform float uFade;
out vec4 o;
void main(){
  float lift = 0.74 + 0.26 * clamp(vNrm.z, 0.0, 1.0);
  vec3 col = mix(uDim, uAccent, vMeta.x) * lift * (0.55 + 0.45 * vMeta.y);
  float a = (0.26 + 0.64 * vMeta.x) * clamp(1.0 - vDist / uFade, 0.12, 1.0);
  o = vec4(col, a);
}`;
const LVS=`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in float aA;
uniform mat4 uVP; out float vA;
void main(){ gl_Position = uVP * vec4(aPos,1.0); vA = aA; }`;
const LFS=`#version 300 es
precision highp float;
in float vA; uniform vec3 uCol; out vec4 o;
void main(){ o = vec4(uCol, vA); }`;

const cv=document.getElementById('c');
const gl=cv.getContext('webgl2',{antialias:true,alpha:false});
function prog(vs,fs){
  const c=(t,s)=>{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);
    if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o;};
  const p=gl.createProgram();
  gl.attachShader(p,c(gl.VERTEX_SHADER,vs));gl.attachShader(p,c(gl.FRAGMENT_SHADER,fs));
  gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw gl.getProgramInfoLog(p);
  return p;}
const P=prog(VS,FS), LP=prog(LVS,LFS);
const hex=h=>[parseInt(h.slice(1,3),16)/255,parseInt(h.slice(3,5),16)/255,
              parseInt(h.slice(5,7),16)/255];
const ACCENT=hex(SCENES[0].style.accent), DIM=hex(SCENES[0].style.provisional);

const vao=gl.createVertexArray(); gl.bindVertexArray(vao);
const cb=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,cb);
gl.bufferData(gl.ARRAY_BUFFER,CUBE,gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,24,0);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,3,gl.FLOAT,false,24,12);
// Sized for the largest scene so switching clips never reallocates.
const MAXN=Math.max(1,...SCENES.map(s=>s.plants.length));
const ib=gl.createBuffer();
const inst=new Float32Array(MAXN*8);
gl.bindBuffer(gl.ARRAY_BUFFER,ib);
gl.bufferData(gl.ARRAY_BUFFER,inst.byteLength,gl.DYNAMIC_DRAW);
[[2,3,0],[3,3,12],[4,2,24]].forEach(function(a){
  gl.enableVertexAttribArray(a[0]);
  gl.vertexAttribPointer(a[0],a[1],gl.FLOAT,false,32,a[2]);
  gl.vertexAttribDivisor(a[0],1);});
gl.bindVertexArray(null);

// --------------------------------------------------------------- line geometry
// Rebuilt per scene: the grid has to span wherever that window's plants landed,
// and the track is that window's own path.
const lvao=gl.createVertexArray();
const lb=gl.createBuffer();
gl.bindVertexArray(lvao);
gl.bindBuffer(gl.ARRAY_BUFFER,lb);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,16,0);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,1,gl.FLOAT,false,16,12);
gl.bindVertexArray(null);
let gridN=0, trackN=0, centre=[0,0,0];

function buildLines(){
  const ys=D.plants.map(p=>p.centre[1]);
  const y0=Math.min(...ys,0)-0.6, y1=Math.max(...ys,0)+0.6;
  const lineV=[];
  const push=(a,b,al)=>{lineV.push(a[0],a[1],a[2],al,b[0],b[1],b[2],al);};
  for(let y=Math.floor(y0*4)/4;y<=y1;y+=0.25) push([-0.75,y,0],[0.75,y,0],0.11);
  for(let x=-0.75;x<=0.7501;x+=0.25) push([x,y0,0],[x,y1,0],0.11);
  push([-0.75,0,0],[0.75,0,0],0.22);
  gridN=lineV.length/4;
  const tr=D.track;
  for(let i=1;i<tr.length;i++)
    push([tr[i-1][0],tr[i-1][1],0.004],[tr[i][0],tr[i][1],0.004],0.5);
  trackN=lineV.length/4-gridN;
  centre=[0,(y0+y1)/2,0];
  gl.bindBuffer(gl.ARRAY_BUFFER,lb);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(lineV),gl.STATIC_DRAW);
}

// -------------------------------------------------------------------- camera
let yaw=-0.62, pitch=0.80, dist=2.05, drag=null;
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];
  cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointerup',()=>{drag=null;});
cv.addEventListener('pointermove',e=>{
  if(!drag)return;
  yaw-=(e.clientX-drag[0])*0.0062;
  pitch=Math.max(0.10,Math.min(1.50,pitch-(e.clientY-drag[1])*0.0052));
  drag=[e.clientX,e.clientY];});
cv.addEventListener('wheel',e=>{e.preventDefault();
  dist=Math.max(0.7,Math.min(9,dist*(1+Math.sign(e.deltaY)*0.09)));},{passive:false});

// ------------------------------------------------- the video IS the clock
const vid=document.getElementById('v');
const ov=document.getElementById('ov');
const octx=ov.getContext('2d');
const scrub=document.getElementById('scrub');
const readout=document.getElementById('read');
const vstate=document.getElementById('vstate');
const playBtn=document.getElementById('play');
let lastF=D.frames-1;

playBtn.onclick=()=>{ vid.paused ? vid.play() : vid.pause(); };
document.getElementById('restart').onclick=()=>{vid.currentTime=0;vid.play();};
vid.addEventListener('play',()=>playBtn.textContent='Pause');
vid.addEventListener('pause',()=>playBtn.textContent='Play');
scrub.addEventListener('input',()=>{vid.pause();vid.currentTime=(+scrub.value)/D.fps;});
// Autoplay can be refused by the browser; if it is, the page must not look broken.
function tryPlay(){ vid.play().catch(()=>{playBtn.textContent='Play';}); }

// ------------------------------------------------------- picking a clip
// Every window was reconstructed the same way by the same code; nothing here
// chooses a flattering one. Some are parked stretches that map one frame's
// worth of row, and those say so, because a demo that quietly skips its dull
// cases is not evidence that it works on an arbitrary clip.
const pick=document.querySelector('#pick .btns');
const pickInfo=document.createElement('span'); pickInfo.id='pickinfo';
if(SCENES.length>1){
  const b=document.createElement('button');
  b.textContent='Random clip';
  b.onclick=()=>loadScene(SCENES.length<2?0:
    (SI+1+Math.floor(Math.random()*(SCENES.length-1)))%SCENES.length);
  pick.appendChild(b);
  const n=document.createElement('button');
  n.textContent='Next';
  n.onclick=()=>loadScene((SI+1)%SCENES.length);
  pick.appendChild(n);
}
document.getElementById('pick').appendChild(pickInfo);

function loadScene(i){
  SI=i; D=SCENES[i];
  lastF=D.frames-1;
  detFrames=Object.keys(D.dets).map(Number).sort((a,b)=>a-b);
  buildLines();
  scrub.max=lastF; scrub.value=0;
  const fld=(k,v)=>'<div class="f"><div class="k">'+k+'</div><div class="v">'+v+'</div></div>';
  document.getElementById('sub').innerHTML=D.stats.map(
    s=>'<div class="stat"><div class="k">'+s[0]+'</div><div class="v'+
       (s[2]?' warn':'')+'">'+s[1]+'</div></div>').join('');
  pickInfo.innerHTML=
    (SCENES.length>1?fld('Clip',(i+1)+' / '+SCENES.length):'')+
    fld('Starts at','t='+D.start_s.toFixed(1)+'s')+
    fld('Plants',D.confirmed)+
    fld('Travel',D.travel.toFixed(2)+' fw')+
    fld('Built at',D.fps_built.toFixed(0)+' fps ('+D.rt.toFixed(1)+'\u00d7)')+
    (D.parked?'<div class="note">Rig parked for this window \u2014 plants in '+
      'view are still placed correctly, but the camera sweeps no new ground.</div>':'');
  vid.src='data:video/mp4;base64,'+D.clip;
  vid.currentTime=0;
  tryPlay();
}

// Detector frames, so the overlay shows what was actually detected rather than
// an interpolation. Between them it holds the last real boxes and says so --
// the same line the pipeline draws: carried boxes are never evidence.
let detFrames=[];
function lastDetFrame(f){
  let best=-1;
  for(const k of detFrames){ if(k<=f) best=k; else break; }
  return best;}

function drawOverlay(frame){
  const w=vid.clientWidth, h=vid.clientHeight;
  if(!w||!h)return;
  const dpr=Math.min(2,devicePixelRatio||1);
  if(ov.width!==Math.round(w*dpr)||ov.height!==Math.round(h*dpr)){
    ov.width=Math.round(w*dpr); ov.height=Math.round(h*dpr);}
  octx.setTransform(dpr,0,0,dpr,0,0);
  octx.clearRect(0,0,w,h);
  const df=lastDetFrame(frame);
  vstate.textContent = df<0 ? '' :
    (df===frame ? 'frame '+frame+' · detector' : 'frame '+frame+' · held');
  if(df<0)return;
  const sx=w/D.src[0], sy=h/D.src[1];
  octx.lineWidth=1.6;
  for(const d of D.dets[df]){
    const u=d[0],v=d[1],bw=d[2],bh=d[3],id=d[4];
    const p=D.byId[id];
    octx.strokeStyle=(p&&p.confirmed)?D.style.accent:'rgba(150,157,167,.7)';
    octx.strokeRect((u-bw/2)*sx,(v-bh/2)*sy,bw*sx,bh*sy);
  }
}

let nConf=0;
function build(frame){
  let n=0; nConf=0;
  for(const p of D.plants){
    let seen=0,last=-1;
    for(const f of p.obs){ if(f<=frame){seen++;last=f;} }
    if(seen<1) continue;
    const conf=Math.min(1,seen/8);
    const fresh=Math.max(0,1-(frame-last)/12);
    const ok=seen>=D.min_obs;
    if(ok) nConf++;
    const o=n*8;
    inst[o]=p.centre[0]; inst[o+1]=p.centre[1]; inst[o+2]=p.extent[2]/2;
    inst[o+3]=p.extent[0]; inst[o+4]=p.extent[1]; inst[o+5]=p.extent[2];
    inst[o+6]=ok?conf:conf*0.42;
    inst[o+7]=fresh;
    n++;}
  gl.bindBuffer(gl.ARRAY_BUFFER,ib);
  if(n) gl.bufferSubData(gl.ARRAY_BUFFER,0,inst.subarray(0,n*8));
  return n;}

function frame_(){
  const cursor=Math.max(0,Math.min(lastF,Math.floor(vid.currentTime*D.fps)));
  if(!vid.paused) scrub.value=cursor;

  const w=cv.clientWidth, h=cv.clientHeight, dpr=Math.min(2,devicePixelRatio||1);
  if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){
    cv.width=Math.round(w*dpr); cv.height=Math.round(h*dpr);}
  gl.viewport(0,0,cv.width,cv.height);
  gl.clearColor(0.043,0.051,0.063,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);

  const sway=Math.sin(performance.now()/7000)*0.085;
  const cp=Math.cos(pitch), sp=Math.sin(pitch);
  const eye=[centre[0]+dist*cp*Math.sin(yaw+sway),
             centre[1]+dist*cp*Math.cos(yaw+sway),
             centre[2]+dist*sp];
  const VP=mul(perspective(0.86,Math.max(0.2,w/h),0.02,60),
               lookAt(eye,centre,[0,0,1]));

  gl.useProgram(LP);
  gl.uniformMatrix4fv(gl.getUniformLocation(LP,'uVP'),false,VP);
  gl.uniform3fv(gl.getUniformLocation(LP,'uCol'),[0.62,0.67,0.74]);
  gl.bindVertexArray(lvao);
  gl.drawArrays(gl.LINES,0,gridN);
  // the rig's path, drawn only as far as it has actually driven
  gl.uniform3fv(gl.getUniformLocation(LP,'uCol'),ACCENT);
  if(trackN>0){
    const seg=Math.max(0,Math.min(trackN,Math.floor(cursor/D.frames*trackN/2)*2));
    if(seg>0) gl.drawArrays(gl.LINES,gridN,seg);}

  const n=build(cursor);
  gl.useProgram(P);
  gl.uniformMatrix4fv(gl.getUniformLocation(P,'uVP'),false,VP);
  gl.uniform3fv(gl.getUniformLocation(P,'uEye'),eye);
  gl.uniform3fv(gl.getUniformLocation(P,'uAccent'),ACCENT);
  gl.uniform3fv(gl.getUniformLocation(P,'uDim'),DIM);
  gl.uniform1f(gl.getUniformLocation(P,'uFade'),dist*3.1);
  gl.bindVertexArray(vao);
  if(n) gl.drawArraysInstanced(gl.TRIANGLES,0,36,n);
  gl.bindVertexArray(null);

  drawOverlay(cursor);
  readout.textContent='t = '+(cursor/D.fps).toFixed(2)+' s  \\u00b7  '
    +nConf+' plants, '+(n-nConf)+' provisional';
  requestAnimationFrame(frame_);}
// Called here, not where it is defined: loadScene touches `detFrames` and
// `lastF`, which are declared further down, and a `let` read before its
// declaration is a ReferenceError rather than undefined.
loadScene(0);
requestAnimationFrame(frame_);
</script>
"""


def scene(d: dict, clip_b64: str) -> dict:
    """One window, reduced to what the page actually draws.

    `realtime.json` carries the full member list for provenance; the viewer
    needs only the frames each plant was seen on, plus the detection boxes to
    draw back over the video. Dropping the rest keeps the payload small next to
    the embedded clip, which is the real weight.
    """
    t = d["timing"]
    plants = [{
        "id": p["id"],
        "centre": [round(c, 4) for c in p["centre_ground"][:2]] + [0],
        "extent": [round(e, 4) for e in p["extent"]],
        "confirmed": p["confirmed"],
        "obs": sorted({m["frame"] for m in p["members"]}),
    } for p in d["plants"]]

    dets: dict[int, list] = {}
    for p in d["plants"]:
        for m in p["members"]:
            if m.get("px"):
                dets.setdefault(m["frame"], []).append(list(m["px"]) + [p["id"]])

    conf_n = sum(1 for p in d["plants"] if p["confirmed"])
    fps = d["clip"]["fps"]
    # Labelled fields rather than one comma-spliced line. A run of facts
    # separated by middots is unreadable at a glance and impossible to scan
    # for the one number you want; real instruments give each its own slot.
    stats = [
        ("Plants", f"{conf_n}", False),
        ("Source frames", f"{d['clip']['frames']}", False),
        ("Built at", f"{t['fps']:.0f} fps", False),
        ("Vs. real time", f"{t['realtime_factor']:.1f}x", False),
        ("Footage", f"{fps:g} fps", False),
        ("Height", "assumed", True),
    ]

    return {
        "plants": plants,
        "byId": {p["id"]: {"confirmed": p["confirmed"]} for p in plants},
        "dets": dets,
        "track": [[round(c, 4) for c in q[:2]] for q in d["camera_track"]],
        "frames": d["clip"]["frames"],
        "fps": fps,
        "src": [640, 480],
        "min_obs": d["min_observations"],
        "style": {"accent": ACCENT, "provisional": PROVISIONAL},
        "clip": clip_b64,
        "stats": stats,
        "start_s": d["clip"]["start_s"],
        "seconds": d["clip"]["seconds"],
        "travel": d["clip"]["travel_frame_widths"],
        "parked": bool(d["clip"].get("parked", False)),
        "confirmed": conf_n,
        "fps_built": t["fps"],
        "rt": t["realtime_factor"],
    }


def build(scenes: list[dict], crop: str, height_source: str, min_obs: int) -> str:
    """Render the page. Everything the browser needs is inlined."""
    return (PAGE
            .replace("__DATA__", json.dumps(scenes, separators=(",", ":")))
            .replace("__TITLE__", f"{crop} — coarse 3D field, built as the clip plays")
            .replace("__ACCENT__", ACCENT)
            .replace("__CROP__", crop))


def render(payload: dict, out: Path, crf: int = CRF) -> Path:
    """realtime.json (one window) or realtime_multi.json (several) -> one page.

    Importable, so realtime3d.py can call it directly and keep the whole thing
    a single command.
    """
    windows = payload.get("windows", [payload])
    scenes = []
    for i, d in enumerate(windows):
        video = REPO / d["clip"]["video"]
        if not video.exists():
            raise SystemExit(f"source clip missing: {video}")
        print(f"  clip {i + 1}/{len(windows)}: cutting "
              f"{d['clip']['seconds']:g}s from t={d['clip']['start_s']:g}s")
        scenes.append(scene(d, encode_clip(video, d["clip"]["start_s"],
                                           d["clip"]["seconds"], crf)))

    first = windows[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(scenes, first["crop"], first["height_source"],
                         first["min_observations"]))
    kb = out.stat().st_size / 1024
    clip_kb = sum(len(s["clip"]) for s in scenes) / 1024
    print(f"-> {out.relative_to(REPO)} ({kb / 1024:.1f} MB self-contained, "
          f"{clip_kb / 1024:.1f} MB of it {len(scenes)} clip(s))")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--in", dest="src", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--crf", type=int, default=CRF,
                    help="clip quality; higher is smaller (26 default, 30 halves it)")
    args = ap.parse_args()

    if args.src:
        src = Path(args.src)
    else:
        multi = WORK / args.crop / "cam3" / "realtime_multi.json"
        src = multi if multi.exists() else WORK / args.crop / "cam3" / "realtime.json"
    if not src.exists():
        raise SystemExit(f"no {src}; run scripts/realtime3d.py {args.crop} first")
    d = json.loads(src.read_text())
    out = Path(args.out) if args.out else RESULTS / f"{args.crop}_realtime.html"
    render(d, out, args.crf)


if __name__ == "__main__":
    main()
