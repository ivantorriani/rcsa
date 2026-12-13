#!/usr/bin/env python3
"""Turn realtime.json into one standalone HTML page you can send to someone.

The page plays the source clip in the top right and builds the 3D field beside
it, in step, so you watch the boxes appear as the rig drives rather than being
handed a finished scene. **The video is the clock**: box positions, the 2D
detection overlay and the rig's position all read `video.currentTime`, so
nothing can drift out of sync with what you are watching, whatever the browser
does with playback speed or dropped frames.

That sync is the point of the page. A static 3D scene proves the geometry
closes; it does not show that it closes *as the footage arrives*, which is the
claim actually worth making.

`viewer.py` uses Plotly, for a good reason it states itself: the output is a
single file that opens in a browser with orbit and zoom already working and can
be sent to someone who has none of this installed. That reasoning still holds.
What does not hold is the size. Plotly.js inlined is about 3.5 MB, so
`docs/demo/cabbage_cam3_boxes.html` is 5.0 MB for 97 boxes. Fine for a point
cloud, absurd for fourteen cuboids.

So this writes raw WebGL2: one cube buffer, one instance buffer, a handful of
shaders. No library, nothing fetched. The clip is base64'd into the page as
well, which is most of the file size -- and it works with the network off,
which is the property that actually mattered.

The look is lifted from Tesla's occupancy visualiser -- the v13/v14 one, not
the v15 "Reality View" that went round in November. Worth keeping those apart,
because they have opposite compute profiles: the occupancy view is a single
feed-forward pass at roughly 10 ms rendered as instanced cubes, while Reality
View is a ~1-billion-parameter video diffusion model that Tesla runs on a
fraction of a three-TRIP budget and which Musk has said is latency-constrained.
The cheap one is the one worth copying, and what makes it read as convincing is
not resolution:

  - uniform instanced boxes, one accent colour, drawn as a translucent fill
    with a bright edge rather than a solid block, so a box reads as a claim
    about where something is and not as the thing itself
  - opacity carrying confidence rather than everything drawn as fact. Tesla's
    own patent (US20250282344A1) renders voxels transparent or opaque by the
    sign of a signed-distance value; the analogue here is sighting count, so a
    plant seen 3 times looks less certain than one seen 8 times
  - ground you can judge scale against, and a contact shadow under each box,
    because a box floating over nothing has neither scale nor place
  - fade with distance so the coarse far field dissolves instead of looking wrong
  - the scene building up over time rather than appearing complete
  - render rate decoupled from perception rate: the display's frame rate of
    smooth camera over 5 Hz of detections, which is why the stride is invisible

Every one of those is free. None of them is a claim about the data.

Three things this page does that the first version did not:

  The colours are measured, not chosen. `palette.py` reads the accent off the
  plants and the soil off the ground, from this crop's own footage. The boxes
  had been orange, which is a colour no cabbage has ever been.

  The ground is soil rather than a wireframe grid: three octaves of value noise
  and a furrow pattern along the driving axis, tinted with the measured soil
  colour. A grid says "this is a diagram"; the claim is about a field.

  The rig is drawn, at the position `camera_track` gives for the current frame.
  This is the one object on screen that is not a measurement -- nothing in
  realtime.json describes a vehicle -- so it is plain grey with no confidence
  shading, and the only part in the accent colour is the nadir camera that the
  footage actually comes from. Its ground footprint is drawn too, one frame
  width by three quarters of one, which is the unit every number here is in.

And the chrome is gone. The header strip and the transport bar were instrument
furniture around a 3D scene; what they held that the page still needs now sits
in the corners, dim, and the rest of the screen is the field. The scrubber went
with them: the clip is three seconds long and loops.

Smoothness, which is mostly not a rendering problem:

  The footage is 15 fps. `ffmpeg`'s `minterpolate` doubles it to 30 with motion
  compensation, which also *shrinks* the file -- interpolated frames are close
  to their neighbours and compress accordingly.

  `currentTime` only advances when a video frame is presented, so reading it
  straight ran the 3D scene at the clip's rate rather than the display's. The
  page anchors on each change and extrapolates between them.

  Camera input writes a target that the camera eases towards, with a fixed
  halving time rather than a fixed step, so orbit and zoom do not inherit the
  pointer's report rate.

  Per-frame sighting counts are computed once per clip instead of being
  recounted from each plant's observation list on every rendered frame.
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

# Fallbacks only. The real palette comes from palette.py, off the footage.
PALETTE = {
    "accent": "#8ef15c",
    "provisional": "#788572",
    "leaf": "#66a049",
    "leaf_hi": "#a7dd81",
    "leaf_lo": "#172b11",
    "soil": "#4f3f3a",
    "soil_dark": "#312622",
    "soil_light": "#705e58",
}
PALETTE_KEYS = tuple(PALETTE)

CRF = 30                  # with the frame doubling below, ~550 KB for 3 s
SMOOTH_FPS = 30           # 0 keeps the source rate


def encode_clip(video: Path, start_s: float, seconds: float, crf: int = CRF,
                smooth_fps: int = SMOOTH_FPS) -> str:
    """Cut the window out of the source clip and base64 it into the page.

    `-ss` goes before `-i` so ffmpeg seeks rather than decoding four minutes to
    throw it away. Audio is dropped; there is none worth keeping.

    The footage is 15 fps, which on a 120 Hz screen next to a smoothly orbiting
    3D scene is the first thing anyone notices. `minterpolate` interpolates it
    to 30 with motion-compensated frames, and because those frames sit between
    their neighbours they cost almost nothing to encode: the doubled clip is
    smaller than the original at the same visual quality. If the filter is not
    available the encode falls back to a straight copy of the source rate,
    because a page that builds is worth more than a page that is smooth.
    """
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "clip.mp4"
        base = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start_s:.4f}",
                "-i", str(video), "-t", f"{seconds:.4f}", "-an"]
        tail = ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(out)]
        vf = (["-vf", f"minterpolate=fps={smooth_fps}:mi_mode=mci:"
                      "mc_mode=aobmc:me_mode=bidir:vsbmc=1"] if smooth_fps else [])
        if subprocess.run(base + vf + tail, capture_output=True).returncode != 0:
            subprocess.run(base + tail, check=True)
        return base64.b64encode(out.read_bytes()).decode("ascii")

PAGE = r"""<!doctype html>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark;
    --canvas:#07080a; --ink:#f2f4f3; --ink-2:#9aa3a0; --ink-3:#5d6563;
    --line:#242827; --accent:__ACCENT__;
    --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, monospace; }
  * { box-sizing: border-box; }
  html, body { height:100%; }
  body { margin:0; background:var(--canvas); color:var(--ink); overflow:hidden;
         font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif; }

  /* The whole page is the scene. Everything else floats over it, dim, in the
     corners, and gets out of the way. */
  #stage { position:fixed; inset:0; }
  #c { position:absolute; inset:0; width:100%; height:100%; display:block; cursor:grab; }
  #c:active { cursor:grabbing; }

  /* nadir camera, top right */
  #vid { position:absolute; top:16px; right:16px; width:30%; max-width:380px;
         min-width:210px; border:1px solid rgba(255,255,255,.16); border-radius:3px;
         overflow:hidden; background:#000; cursor:pointer;
         box-shadow:0 10px 30px rgba(0,0,0,.55); }
  #vid video { display:block; width:100%; }
  #ov { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
  #vlabel { position:absolute; left:0; right:0; bottom:0; padding:5px 8px;
            background:linear-gradient(transparent,rgba(0,0,0,.8));
            font-family:var(--mono); font-size:10px; letter-spacing:.04em;
            color:var(--ink-2); display:flex; justify-content:space-between;
            pointer-events:none; }

  /* next clip, bottom right */
  #ctl { position:absolute; right:16px; bottom:16px; display:flex; gap:8px; }
  button { background:rgba(12,14,13,.72); color:var(--ink-2);
           border:1px solid rgba(255,255,255,.16); border-radius:3px;
           padding:7px 14px; font:inherit; font-size:12px; cursor:pointer;
           backdrop-filter:blur(6px); -webkit-backdrop-filter:blur(6px);
           transition:color .15s, border-color .15s, background .15s; }
  button:hover { color:var(--ink); border-color:var(--accent);
                 background:rgba(20,26,22,.85); }

  /* readout, bottom left -- three dim lines, no chrome */
  #vlabel .warn { color:#e7b25c; }
</style>
<div id="stage">
  <canvas id="c"></canvas>
  <div id="vid">
    <video id="v" muted playsinline autoplay loop></video>
    <canvas id="ov"></canvas>
    <div id="vlabel"><span id="vsrc">nadir camera</span><span id="vstate"></span></div>
  </div>
  <div id="ctl"><button id="next">Next clip &rsaquo;</button></div>
</div>
<script>
const SCENES = __DATA__;
const PAL = __PAL__;
let SI = 0, D = SCENES[__START__];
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
const hex=h=>[parseInt(h.slice(1,3),16)/255,parseInt(h.slice(3,5),16)/255,
              parseInt(h.slice(5,7),16)/255];
const ACCENT=hex(PAL.accent), DIM=hex(PAL.provisional);
const LEAF=hex(PAL.leaf), LEAF_HI=hex(PAL.leaf_hi), LEAF_LO=hex(PAL.leaf_lo);
const SOIL=hex(PAL.soil), SOIL_D=hex(PAL.soil_dark), SOIL_L=hex(PAL.soil_light);
const BG=[0.027,0.031,0.039];

// ------------------------------------------------------------------ geometry
// position + normal only; the face coordinates the fragment shader needs for
// its edge rim are recovered from the position, which is cheaper than shipping
// a third attribute for a shape whose faces are axis-aligned unit squares.
const CUBE=(()=>{const p=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],
                          [-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]];
  const f=[[0,1,2,3,0,0,-1],[5,4,7,6,0,0,1],[4,5,1,0,0,-1,0],
           [6,7,3,2,0,1,0],[7,4,0,3,-1,0,0],[5,6,2,1,1,0,0]];
  const o=[];
  for(const q of f){const a=q[0],b=q[1],c=q[2],d=q[3], n=q.slice(4);
    for(const i of [a,b,c,a,c,d]) o.push(p[i][0],p[i][1],p[i][2],n[0],n[1],n[2]);}
  return new Float32Array(o);})();

// ------------------------------------------------------------------- shaders
// One instanced-cube program draws both the plants and the rig. `iMeta.w` is a
// kind tag and the fragment shader branches on it: a box is translucent with a
// bright edge, the rig is solid and lit. Two programs would duplicate the
// vertex path for no gain.
// A cabbage, at the resolution this page has any business claiming: an
// ellipsoid inscribed in the box, with creases running out from the crown. The
// box says where the detector put something; the head says what the something
// was. Nothing about the shape is measured -- the extents are the box's, and
// the box is already an assumed size -- so it stays a smooth solid rather than
// pretending to leaf geometry it does not have.
const DOME=(()=>{const S=22,R=13,v=[];
  const q=(i,j)=>{const u=i/S*Math.PI*2, a=j/R*Math.PI;
    return [0.5*Math.sin(a)*Math.cos(u), 0.5*Math.sin(a)*Math.sin(u),
            0.5*Math.cos(a)];};
  for(let j=0;j<R;j++) for(let i=0;i<S;i++){
    const a=q(i,j), b=q(i+1,j), c=q(i+1,j+1), d=q(i,j+1);
    for(const w of [a,b,c,a,c,d]) v.push(w[0],w[1],w[2], w[0]*2,w[1]*2,w[2]*2);}
  return new Float32Array(v);})();
const DOME_N=DOME.length/6;

const VS=`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec3 iCtr;
layout(location=3) in vec3 iExt;
layout(location=4) in vec4 iMeta;   // conf, anim, fresh, kind
layout(location=5) in float iYaw;
uniform mat4 uVP; uniform vec3 uEye;
out vec3 vNrm; out vec4 vMeta; out float vDist; out vec2 vUV; out vec2 vFace;
vec2 rot(vec2 p, float a){ float s=sin(a), c=cos(a); return vec2(p.x*c+p.y*s, -p.x*s+p.y*c); }
void main(){
  // boxes grow into place instead of appearing; the ease is on anim, which the
  // CPU already computed from continuous video time, so it is frame-rate free.
  float scl = mix(0.62, 1.0, iMeta.y);
  vec3 e = iExt * (iMeta.w < 0.5 ? scl : 1.0);
  vec3 l = aPos * e;
  vec3 w = vec3(rot(l.xy, iYaw), l.z) + iCtr;
  gl_Position = uVP * vec4(w,1.0);
  vNrm = vec3(rot(aNrm.xy, iYaw), aNrm.z);
  vMeta = iMeta; vDist = length(w - uEye);
  vec3 q = aPos + 0.5;
  bool fz = abs(aNrm.z) > 0.5, fx = abs(aNrm.x) > 0.5;
  vUV   = fz ? q.xy : (fx ? q.yz : q.xz);
  vFace = fz ? e.xy : (fx ? e.yz : e.xz);
}`;
const FS=`#version 300 es
precision highp float;
in vec3 vNrm; in vec4 vMeta; in float vDist; in vec2 vUV; in vec2 vFace;
uniform vec3 uAccent, uDim, uBg; uniform float uFade, uRim;
out vec4 o;
void main(){
  float fade = clamp(1.0 - vDist/uFade, 0.08, 1.0);
  float kind = vMeta.w;
  if(kind > 0.5){
    // the rig: solid, lit from one direction, no edge treatment. It is the one
    // object on screen that is not a measurement, so it should not borrow the
    // visual language the measurements use.
    vec3 c = kind < 1.5 ? vec3(0.56,0.59,0.60)
           : kind < 2.5 ? vec3(0.09,0.10,0.11)
                        : uAccent;
    float l = 0.52 + 0.58 * clamp(dot(normalize(vNrm),
                                      normalize(vec3(0.34,0.52,0.78))), 0.0, 1.0);
    vec3 col = mix(uBg, c * l, fade);
    o = vec4(col, kind < 2.5 ? 1.0 : 0.82);
    return;
  }
  float conf = vMeta.x, anim = vMeta.y, fresh = vMeta.z;
  // distance to the nearest edge of this face, in world units, so the rim is
  // the same thickness on a small box as on a large one
  vec2 d = min(vUV, 1.0 - vUV) * vFace;
  float edge = min(d.x, d.y);
  // widen the transition by one pixel's worth of world units, or a far box's
  // edge turns into a crawling line of aliasing
  float aa = fwidth(edge);
  float rim = 1.0 - smoothstep(uRim*0.45 - aa, uRim*1.35 + aa, edge);
  vec3 base = mix(mix(uDim, uAccent, 0.45), uAccent, conf);
  float lift = 0.70 + 0.30 * clamp(vNrm.z, 0.0, 1.0);
  vec3 fill = base * lift * (0.44 + 0.16 * fresh);
  vec3 rimc = mix(base, vec3(1.0), 0.02 + 0.14 * fresh);
  float aFill = (0.10 + 0.15 * conf) * (vNrm.z > 0.5 ? 1.35 : 1.0);
  float aRim  = 0.82 + 0.18 * conf;
  vec3 col = mix(fill, rimc, rim);
  float a = mix(aFill, aRim, rim) * anim * fade;
  o = vec4(mix(uBg, col, fade), a);
}`;

const HVS=`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec3 iCtr;
layout(location=3) in vec3 iExt;
layout(location=4) in vec4 iMeta;
uniform mat4 uVP; uniform vec3 uEye;
out vec3 vN; out vec3 vL; out vec4 vM; out float vDist;
void main(){
  float scl = mix(0.50, 0.94, iMeta.y);
  vec3 e = iExt * vec3(scl, scl, scl*1.06);
  vec3 w = iCtr + aPos * e;
  gl_Position = uVP * vec4(w,1.0);
  // an ellipsoid's normal is not its sphere's normal once the axes differ
  vN = normalize(aNrm / max(e, vec3(1e-4)));
  vL = aPos; vM = iMeta; vDist = length(w - uEye);
}`;
const HFS=`#version 300 es
precision highp float;
in vec3 vN; in vec3 vL; in vec4 vM; in float vDist;
uniform vec3 uLeaf, uLeafHi, uLeafLo, uDim, uBg; uniform float uFade;
out vec4 o;
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
float vn(vec2 p){
  vec2 i = floor(p), f = fract(p), u = f*f*(3.0-2.0*f);
  return mix(mix(h21(i), h21(i+vec2(1,0)), u.x),
             mix(h21(i+vec2(0,1)), h21(i+vec2(1,1)), u.x), u.y);
}
void main(){
  float up = clamp(vN.z, 0.0, 1.0);
  float lam = clamp(dot(vN, normalize(vec3(0.32,0.46,0.83))), 0.0, 1.0);
  float ang = atan(vL.y, vL.x);
  float r = clamp(length(vL.xy) * 2.0, 0.0, 1.0);     // 0 crown, 1 equator
  // wrapper leaves: creases radiating from the crown, deepening outwards
  float crease = 0.5 + 0.5*sin(ang*7.0 + r*2.4 + vn(vL.xy*9.0)*1.6);
  float mott = vn(vL.xy*26.0 + vL.z*7.0);
  vec3 col = mix(uLeafLo, uLeaf, 0.34 + 0.66*mix(1.0, crease, 0.70*r));
  col = mix(col, uLeafHi, 0.60*up*up*(0.35 + 0.65*lam) + 0.13*mott);
  // the creases shade as well as colour, and deepen towards the outside the
  // way a head's wrapper leaves do
  col *= (0.74 + 0.34*lam) * (0.82 + 0.30*mix(1.0, crease, r));
  // a plant seen twice is still a guess at a plant, but only a little greyer
  // for it -- the box above it is where that argument is made
  col = mix(mix(uDim*0.8, col, 0.72), col, vM.x);
  float fade = clamp(1.0 - vDist/uFade, 0.10, 1.0);
  o = vec4(mix(uBg, col, fade), 1.0);
}`;

// Soil. Three octave bands do different jobs: broad for patchiness, clods for
// the lumps that make it read as tilled rather than painted, grain for the top
// of the crust. The grain is faded out with distance because a 170-cycle noise
// sampled at a grazing angle aliases, and the aliasing looks like the frame
// rate stuttering even when it is not.
const GVS=`#version 300 es
layout(location=0) in vec2 aXY;
uniform mat4 uVP; out vec2 vXY;
void main(){ vXY = aXY; gl_Position = uVP * vec4(aXY, 0.0, 1.0); }`;
const GFS=`#version 300 es
precision highp float;
in vec2 vXY;
uniform vec3 uSoil, uSoilD, uSoilL, uBg, uEye;
uniform float uFade;
uniform vec3 uField;        // centre x, centre y, lit radius
out vec4 o;
float h21(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7))) * 43758.5453); }
float vn(vec2 p){
  vec2 i = floor(p), f = fract(p), u = f*f*(3.0-2.0*f);
  return mix(mix(h21(i), h21(i+vec2(1,0)), u.x),
             mix(h21(i+vec2(0,1)), h21(i+vec2(1,1)), u.x), u.y);
}
float fbm(vec2 p, int n){
  float a = 0.5, s = 0.0;
  for(int i=0;i<6;i++){ if(i>=n) break; s += a*vn(p); p *= 2.03; a *= 0.5; }
  return s;
}
void main(){
  vec2 p = vXY;
  float dist = length(vec3(p,0.0) - uEye);
  float near = clamp(1.0 - dist/(uFade*0.95), 0.0, 1.0);
  float broad = fbm(p*7.5, 4);
  float clod  = fbm(p*38.0 + 11.3, 4);
  float grain = fbm(p*165.0 + 4.7, 2) * near;
  // the rig drives along y, so the tilth runs in stripes that vary with x.
  // The broad octave wanders the phase, because a field ploughed to a perfect
  // sine wave looks like a shader, which is what it is.
  float fur = pow(0.5 + 0.5*sin(p.x*30.0 + broad*3.2), 1.6);
  float t = clamp(0.30*broad + 0.46*clod + 0.24*grain, 0.0, 1.0);
  vec3 col = mix(uSoilD, uSoil, smoothstep(0.10, 0.58, t));
  col = mix(col, uSoilL, smoothstep(0.50, 0.95, t) * 0.95);
  col *= 0.88 + 0.26*fur;
  col += uSoilL * 0.14 * smoothstep(0.64, 0.98, clod) * fur * near;
  // the measured soil is a dark wet brown at V=0.31, which is the truth about
  // the afternoon it was filmed and too dark to see against a black page; the
  // exposure is lifted here rather than in the measurement, so palette.json
  // stays the number that came off the footage
  col *= 1.40;
  // The lit ground is a pool around the window the rig drove, falling off into
  // black -- past that this page knows nothing, and drawing lit soil out there
  // says otherwise. Keyed to the field rather than to the camera so that
  // zooming changes what you can see, not how bright the world is.
  float r = length(p - uField.xy);
  float vig = 1.0 - smoothstep(uField.z*0.34, uField.z, r);
  o = vec4(mix(uBg, col, vig*(0.74+0.26*near)), 1.0);
}`;

// Contact shadow and footprint ring, one instanced quad each. A box with
// nothing under it floats; this is the cheapest fix there is.
const SVS=`#version 300 es
layout(location=0) in vec2 aQ;
layout(location=1) in vec4 iD;      // x, y, radius, alpha
uniform mat4 uVP; out vec2 vQ; out float vA;
void main(){ vQ = aQ; vA = iD.w;
  gl_Position = uVP * vec4(iD.xy + aQ*iD.z, 0.0015, 1.0); }`;
const SFS=`#version 300 es
precision highp float;
in vec2 vQ; in float vA;
uniform vec3 uAccent, uLeaf, uLeafLo;
out vec4 o;
void main(){
  float d = length(vQ);
  float ang = atan(vQ.y, vQ.x);
  float shadow = 1.0 - smoothstep(0.10, 0.86, d);
  // the outer leaves, which on a cabbage spread past the head and so past the
  // box drawn round it: six lobes with tips and gaps, not a soft ring, because
  // a soft ring at this size reads as a glow and a glow reads as a signal
  float k = sin(ang*6.0);
  float lobe = 0.56 + 0.28*pow(abs(k), 0.55);
  float skirt = 1.0 - smoothstep(lobe - 0.07, lobe, d);
  vec3 leaf = mix(uLeafLo, uLeaf, 0.34 + 0.66*abs(k)) * (1.02 - 0.34*d);
  float ring = smoothstep(0.50, 0.545, d) * (1.0 - smoothstep(0.545, 0.60, d));
  vec4 c = vec4(0.0, 0.0, 0.0, shadow*0.55);
  c = mix(c, vec4(leaf, max(c.a, skirt*0.86)), skirt);
  c = mix(c, vec4(uAccent, max(c.a, ring*0.80)), ring);
  o = vec4(c.rgb, c.a * vA);
}`;

// The travelled path, as a ribbon rather than GL_LINES: line width above 1px
// is not portable, and a 1px path across a textured ground disappears.
const RVS=`#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in float aEdge;
layout(location=2) in float aS;
uniform mat4 uVP; out float vE; out float vS;
void main(){ vE = aEdge; vS = aS; gl_Position = uVP * vec4(aPos,1.0); }`;
const RFS=`#version 300 es
precision highp float;
in float vE; in float vS; uniform vec3 uAccent; uniform float uProg; out vec4 o;
void main(){
  if(vS > uProg) discard;
  float w = 1.0 - abs(vE);
  float tail = smoothstep(0.0, 0.30, uProg - vS);     // older path is dimmer
  // a dark rut with a thin lit spine: a glowing stripe across soil reads as a
  // light, and the rig did not leave a light behind it
  float core = smoothstep(0.62, 1.0, w);
  float a = (0.34*w*w + 0.50*core) * (0.45 + 0.55*(1.0-tail));
  o = vec4(mix(vec3(0.0), uAccent, core), a);
}`;

const cv=document.getElementById('c');
const gl=cv.getContext('webgl2',{antialias:true,alpha:false,powerPreference:'high-performance'});
function prog(vs,fs){
  const c=(t,s)=>{const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);
    if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o;};
  const p=gl.createProgram();
  gl.attachShader(p,c(gl.VERTEX_SHADER,vs));gl.attachShader(p,c(gl.FRAGMENT_SHADER,fs));
  gl.linkProgram(p);
  if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw gl.getProgramInfoLog(p);
  return p;}
// Uniform locations are looked up once. Doing it per draw is a string lookup
// into the driver sixty times a second for no reason.
function U(p,names){const m={};for(const n of names)m[n]=gl.getUniformLocation(p,n);return m;}
const P=prog(VS,FS), uP=U(P,['uVP','uEye','uAccent','uDim','uBg','uFade','uRim']);
const G=prog(GVS,GFS), uG=U(G,['uVP','uSoil','uSoilD','uSoilL','uBg','uEye',
                                'uFade','uField']);
const S=prog(SVS,SFS), uS=U(S,['uVP','uAccent','uLeaf','uLeafLo']);
const H=prog(HVS,HFS), uH=U(H,['uVP','uEye','uLeaf','uLeafHi','uLeafLo','uDim',
                               'uBg','uFade']);
const R=prog(RVS,RFS), uR=U(R,['uVP','uAccent','uProg']);

// ------------------------------------------------------------------- buffers
const cubeBuf=gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER,cubeBuf);
gl.bufferData(gl.ARRAY_BUFFER,CUBE,gl.STATIC_DRAW);

const STRIDE=44;   // ctr3 ext3 meta4 yaw1
function instVao(buf){
  const a=gl.createVertexArray(); gl.bindVertexArray(a);
  gl.bindBuffer(gl.ARRAY_BUFFER,cubeBuf);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,24,0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,3,gl.FLOAT,false,24,12);
  gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  [[2,3,0],[3,3,12],[4,4,24],[5,1,40]].forEach(function(q){
    gl.enableVertexAttribArray(q[0]);
    gl.vertexAttribPointer(q[0],q[1],gl.FLOAT,false,STRIDE,q[2]);
    gl.vertexAttribDivisor(q[0],1);});
  gl.bindVertexArray(null); return a;}

// Sized for the largest scene so switching clips never reallocates.
const MAXN=Math.max(1,...SCENES.map(s=>s.plants.length));
const boxBuf=gl.createBuffer(), box=new Float32Array(MAXN*11);
gl.bindBuffer(gl.ARRAY_BUFFER,boxBuf);
gl.bufferData(gl.ARRAY_BUFFER,box.byteLength,gl.DYNAMIC_DRAW);
const boxVao=instVao(boxBuf);

// Same instance buffer as the boxes -- one plant, two meshes, one upload.
const domeBuf=gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER,domeBuf);
gl.bufferData(gl.ARRAY_BUFFER,DOME,gl.STATIC_DRAW);
const domeVao=gl.createVertexArray(); gl.bindVertexArray(domeVao);
gl.bindBuffer(gl.ARRAY_BUFFER,domeBuf);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,24,0);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,3,gl.FLOAT,false,24,12);
gl.bindBuffer(gl.ARRAY_BUFFER,boxBuf);
[[2,3,0],[3,3,12],[4,4,24]].forEach(function(q){
  gl.enableVertexAttribArray(q[0]);
  gl.vertexAttribPointer(q[0],q[1],gl.FLOAT,false,STRIDE,q[2]);
  gl.vertexAttribDivisor(q[0],1);});
gl.bindVertexArray(null);

const RIG_MAX=24;
const rigBuf=gl.createBuffer(), rig=new Float32Array(RIG_MAX*11);
gl.bindBuffer(gl.ARRAY_BUFFER,rigBuf);
gl.bufferData(gl.ARRAY_BUFFER,rig.byteLength,gl.DYNAMIC_DRAW);
const rigVao=instVao(rigBuf);

const shBuf=gl.createBuffer(), sh=new Float32Array(MAXN*4);
const shVao=gl.createVertexArray(); gl.bindVertexArray(shVao);
const quad=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,quad);
gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(
  [-1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1]),gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,2,gl.FLOAT,false,8,0);
gl.bindBuffer(gl.ARRAY_BUFFER,shBuf);
gl.bufferData(gl.ARRAY_BUFFER,sh.byteLength,gl.DYNAMIC_DRAW);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,4,gl.FLOAT,false,16,0);
gl.vertexAttribDivisor(1,1);
gl.bindVertexArray(null);

const gndVao=gl.createVertexArray(); gl.bindVertexArray(gndVao);
const gndBuf=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,gndBuf);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,2,gl.FLOAT,false,8,0);
gl.bindVertexArray(null);

const ribVao=gl.createVertexArray(); gl.bindVertexArray(ribVao);
const ribBuf=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,ribBuf);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,3,gl.FLOAT,false,20,0);
gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1,1,gl.FLOAT,false,20,12);
gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2,1,gl.FLOAT,false,20,16);
gl.bindVertexArray(null);
let ribN=0, centre=[0,0,0], span=1;

function buildStatic(){
  const xs=D.plants.map(p=>p.centre[0]).concat(D.track.map(t=>t[0]));
  const ys=D.plants.map(p=>p.centre[1]).concat(D.track.map(t=>t[1]));
  const x0=Math.min(...xs,0), x1=Math.max(...xs,0);
  const y0=Math.min(...ys,0), y1=Math.max(...ys,0);
  centre=[(x0+x1)/2,(y0+y1)/2,0.03];
  span=Math.max(0.8, Math.max(x1-x0, y1-y0));
  // the soil runs well past the plants: the field does not stop where the
  // detections do, and a visible edge to the ground would say that it does
  const pad=span*2.2+1.6;
  const v=[centre[0]-pad,centre[1]-pad, centre[0]+pad,centre[1]-pad,
           centre[0]+pad,centre[1]+pad, centre[0]-pad,centre[1]-pad,
           centre[0]+pad,centre[1]+pad, centre[0]-pad,centre[1]+pad];
  gl.bindBuffer(gl.ARRAY_BUFFER,gndBuf);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(v),gl.STATIC_DRAW);

  const tr=D.path, W=0.045, rv=[];
  for(let i=0;i<tr.length;i++){
    const a=tr[Math.max(0,i-1)], b=tr[Math.min(tr.length-1,i+1)];
    let dx=b[0]-a[0], dy=b[1]-a[1];
    const L=Math.hypot(dx,dy)||1; dx/=L; dy/=L;
    const nx=-dy*W, ny=dx*W, s=tr.length>1?i/(tr.length-1):0;
    rv.push(tr[i][0]-nx,tr[i][1]-ny,0.0025,-1,s,
            tr[i][0]+nx,tr[i][1]+ny,0.0025, 1,s);}
  ribN=rv.length/5;
  gl.bindBuffer(gl.ARRAY_BUFFER,ribBuf);
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(rv),gl.STATIC_DRAW);
}

// -------------------------------------------------------------------- camera
// Orbit targets are what the input writes; the camera eases towards them every
// frame. Dragging a value directly makes a mouse wheel feel like a staircase
// and a pointer move feel like whatever rate the pointer reports at.
let yaw=-0.62, pitch=0.80, dist=2.05;
let tYaw=yaw, tPitch=pitch, tDist=dist, drag=null;
cv.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];
  cv.setPointerCapture(e.pointerId);});
cv.addEventListener('pointerup',()=>{drag=null;});
cv.addEventListener('pointercancel',()=>{drag=null;});
cv.addEventListener('pointermove',e=>{
  if(!drag)return;
  tYaw-=(e.clientX-drag[0])*0.0062;
  tPitch=Math.max(0.12,Math.min(1.45,tPitch-(e.clientY-drag[1])*0.0052));
  drag=[e.clientX,e.clientY];});
cv.addEventListener('wheel',e=>{e.preventDefault();
  tDist=Math.max(0.6,Math.min(9,tDist*Math.exp(e.deltaY*0.0014)));},{passive:false});

// ------------------------------------------------- the video IS the clock
const vid=document.getElementById('v');
const ov=document.getElementById('ov');
const octx=ov.getContext('2d');
const vstate=document.getElementById('vstate');
const vsrc=document.getElementById('vsrc');
document.getElementById('vid').onclick=()=>{vid.paused?vid.play():vid.pause();};
document.getElementById('next').onclick=()=>loadScene((SI+1)%SCENES.length);
addEventListener('keydown',e=>{
  if(e.code==='Space'){e.preventDefault();vid.paused?vid.play():vid.pause();}
  if(e.key==='n'||e.key==='N') loadScene((SI+1)%SCENES.length);});
function tryPlay(){ vid.play().catch(()=>{}); }

// `currentTime` only advances when a video frame is presented, so reading it
// straight gives the 3D scene the clip's frame rate rather than the display's.
// Anchor on each change and extrapolate between them, capped at one video
// frame so a stall cannot run the scene ahead of the footage.
let anchorT=0, anchorW=0, lastCT=-1;
function videoTime(now){
  const ct=vid.currentTime;
  if(ct!==lastCT){ lastCT=ct; anchorT=ct; anchorW=now; }
  if(vid.paused) return anchorT;
  return anchorT + Math.min((now-anchorW)/1000, 1/24);}

// Per-frame sighting counts, computed once per clip. The old page recounted
// every plant's whole observation list on every rendered frame, which is
// 60 Hz of work to answer a question with 45 possible answers.
function prep(D){
  if(D.ready) return;
  D.detFrames=Object.keys(D.dets).map(Number).sort((a,b)=>a-b);
  D.detMap={};
  for(const f of D.detFrames){
    const m={}; for(const d of D.dets[f]) m[d[4]]=d; D.detMap[f]=m;}
  // Optical flow on a rig moving a few centimetres a frame puts a jitter on
  // the track that is noise, not motion. A five-frame box filter takes it out.
  // The rig is drawn on the filtered line and so is its rut, so what you see is
  // one path and not a vehicle skating beside its own trail; the plant
  // positions are untouched, and those are the measurement.
  const tr=D.track, sm=[];
  for(let i=0;i<tr.length;i++){
    let x=0,y=0,c=0;
    for(let k=Math.max(0,i-2);k<=Math.min(tr.length-1,i+2);k++){
      x+=tr[k][0]; y+=tr[k][1]; c++;}
    sm.push([x/c,y/c]);}
  D.path=sm;
  for(const p of D.plants){
    const n=D.frames, seen=new Int16Array(n), last=new Int16Array(n);
    let k=0,c=0,l=-1;
    for(let f=0;f<n;f++){
      while(k<p.obs.length && p.obs[k]<=f){ l=p.obs[k]; k++; c++; }
      seen[f]=c; last[f]=l;}
    p.seen=seen; p.last=last;
    p.first=p.obs.length?p.obs[0]:1e9;}
  D.ready=true;}

function loadScene(i){
  SI=i; D=SCENES[i]; prep(D);
  buildStatic();
  tYaw=yaw=-0.62; tPitch=pitch=0.80; tDist=dist=Math.max(2.35,span*1.9+0.95);
  vsrc.innerHTML='nadir camera'+
    (D.parked?' · <span class="warn">rig parked</span>':'');
  vid.src='data:video/mp4;base64,'+D.clip;
  vid.currentTime=0;
  tryPlay();}

// Detection overlay. Between detector frames the boxes are interpolated rather
// than held: the pipeline is right that a carried box is not evidence, but the
// honest statement about that is the label, which still says `held`. Freezing
// the rectangle for four frames and then jumping it does not make the claim
// more conservative, it just looks broken.
function drawOverlay(tf){
  const w=vid.clientWidth, h=vid.clientHeight;
  if(!w||!h)return;
  const dpr=Math.min(2,devicePixelRatio||1);
  if(ov.width!==Math.round(w*dpr)||ov.height!==Math.round(h*dpr)){
    ov.width=Math.round(w*dpr); ov.height=Math.round(h*dpr);}
  octx.setTransform(dpr,0,0,dpr,0,0);
  octx.clearRect(0,0,w,h);
  const F=D.detFrames;
  if(!F.length) return;
  let i=0; while(i+1<F.length && F[i+1]<=tf) i++;
  const a=F[i], b=F[Math.min(F.length-1,i+1)];
  const t=b>a?Math.max(0,Math.min(1,(tf-a)/(b-a))):0;
  const A=D.detMap[a], B=D.detMap[b];
  const sx=w/D.src[0], sy=h/D.src[1];
  const ids=new Set(Object.keys(A).concat(Object.keys(B)));
  for(const id of ids){
    const p=A[id], q=B[id];
    let bx, fadeA=1;
    if(p&&q){ bx=[0,1,2,3].map(k=>p[k]+(q[k]-p[k])*t); }
    else if(p){ bx=p; fadeA=1-t*0.85; }
    else { bx=q; fadeA=0.15+t*0.85; }
    const pl=D.byId[id], ok=pl&&pl.confirmed;
    const x=(bx[0]-bx[2]/2)*sx, y=(bx[1]-bx[3]/2)*sy,
          bw=bx[2]*sx, bh=bx[3]*sy;
    // corner brackets, not a full rectangle: the box edges run straight through
    // the leaves they are meant to be delimiting
    const c=Math.max(5,Math.min(bw,bh)*0.22);
    octx.globalAlpha=fadeA*(ok?0.95:0.5);
    octx.strokeStyle=ok?PAL.accent:'rgba(173,181,176,.9)';
    octx.lineWidth=ok?1.8:1.2;
    octx.lineJoin='round';
    octx.beginPath();
    octx.moveTo(x,y+c); octx.lineTo(x,y); octx.lineTo(x+c,y);
    octx.moveTo(x+bw-c,y); octx.lineTo(x+bw,y); octx.lineTo(x+bw,y+c);
    octx.moveTo(x+bw,y+bh-c); octx.lineTo(x+bw,y+bh); octx.lineTo(x+bw-c,y+bh);
    octx.moveTo(x+c,y+bh); octx.lineTo(x,y+bh); octx.lineTo(x,y+bh-c);
    octx.stroke();
  }
  octx.globalAlpha=1;
}

// ----------------------------------------------------------------- the rig
// Not a measurement: nothing in realtime.json describes a vehicle. It is drawn
// from the camera track, which *is* measured, so where it sits is real and what
// it looks like is not. Hence plain grey, no confidence shading, and the one
// accent part is the nadir camera itself.
// A gantry, not a car, and its height is not a free choice: the unit on this
// page is one frame width on the soil, so a camera that covers 1.0 of it at
// anything like a normal lens sits about half a unit up -- 2*h*tan(hfov/2) = 1
// puts h at 0.5 for a 90 degree horizontal field. Drawn at that height, with
// the wheels outside the row it straddles. Small, because it is a position
// indicator and anything bigger buries the boxes it is there to place.
const RIG=[
  [-0.240,-0.130, 0.055, 0.040,0.110,0.110, 2],   // wheels
  [ 0.240,-0.130, 0.055, 0.040,0.110,0.110, 2],
  [-0.240, 0.130, 0.055, 0.040,0.110,0.110, 2],
  [ 0.240, 0.130, 0.055, 0.040,0.110,0.110, 2],
  [-0.240,-0.130, 0.265, 0.026,0.026,0.42,  1],   // legs
  [ 0.240,-0.130, 0.265, 0.026,0.026,0.42,  1],
  [-0.240, 0.130, 0.265, 0.026,0.026,0.42,  1],
  [ 0.240, 0.130, 0.265, 0.026,0.026,0.42,  1],
  [-0.240, 0.000, 0.468, 0.034,0.300,0.034, 1],   // side rails
  [ 0.240, 0.000, 0.468, 0.034,0.300,0.034, 1],
  [ 0.000, 0.000, 0.492, 0.520,0.090,0.030, 1],   // cross beam
  [ 0.000, 0.000, 0.455, 0.072,0.086,0.042, 3],   // the nadir camera itself
  [ 0.000, 0.105, 0.520, 0.016,0.016,0.060, 3],   // beacon
];
let rigYaw=Math.PI;
function rigPose(tf){
  const tr=D.path;
  if(tr.length<2) return [0,0,rigYaw];
  const u=Math.max(0,Math.min(tr.length-1,tf));
  const i=Math.floor(u), j=Math.min(tr.length-1,i+1), s=u-i;
  const x=tr[i][0]+(tr[j][0]-tr[i][0])*s, y=tr[i][1]+(tr[j][1]-tr[i][1])*s;
  // heading over a window, not between neighbours: per-frame flow noise on a
  // nearly stationary rig would spin it on the spot
  const k0=Math.max(0,i-5), k1=Math.min(tr.length-1,i+5);
  const dx=tr[k1][0]-tr[k0][0], dy=tr[k1][1]-tr[k0][1];
  if(Math.hypot(dx,dy)>0.004){
    const want=Math.atan2(dx,dy);
    let d=((want-rigYaw+Math.PI*3)%(Math.PI*2))-Math.PI;
    rigYaw+=d*0.08;}
  return [x,y,rigYaw];}

function fillRig(tf){
  const [x,y,ya]=rigPose(tf);
  const ca=Math.cos(ya), sa=Math.sin(ya);
  let n=0;
  // local coordinates throughout, centre included: the shader rotates each
  // instance's geometry about its own centre, so a centre left unrotated would
  // put a part in the wrong place the moment the rig is not axis-aligned
  const put=(lx,ly,lz,ex,ey,ez,kind)=>{
    const o=n*11;
    rig[o]=x+lx*ca+ly*sa; rig[o+1]=y-lx*sa+ly*ca; rig[o+2]=lz;
    rig[o+3]=ex; rig[o+4]=ey; rig[o+5]=ez;
    rig[o+6]=1; rig[o+7]=1; rig[o+8]=0; rig[o+9]=kind;
    rig[o+10]=ya; n++;};
  for(const q of RIG) put(q[0],q[1],q[2],q[3],q[4],q[5],q[6]);
  // what the nadir camera is covering right now: one frame width by three
  // quarters of one, which is the unit every other number on this page is in
  const FW=1.0, FH=0.75, T=0.006;
  put(0,-FH/2, 0.001, FW, T, 0.0015, 3);
  put(0, FH/2, 0.001, FW, T, 0.0015, 3);
  put(-FW/2,0, 0.001, T, FH, 0.0015, 3);
  put( FW/2,0, 0.001, T, FH, 0.0015, 3);
  gl.bindBuffer(gl.ARRAY_BUFFER,rigBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER,0,rig.subarray(0,n*11));
  return n;}

// ------------------------------------------------------------------ plants
function fillBoxes(tf){
  const f=Math.max(0,Math.min(D.frames-1,Math.floor(tf)));
  let n=0;
  for(const p of D.plants){
    const seen=p.seen[f];
    if(seen<1) continue;
    const conf=Math.min(1,seen/8);
    const fresh=Math.max(0,1-(tf-p.last[f])/12);
    // continuous, so the grow-in is smooth whatever the render rate is
    const a=Math.max(0,Math.min(1,(tf-p.first)/(D.fps*0.42)));
    const anim=1-Math.pow(1-a,3);
    const ok=seen>=D.min_obs;
    const o=n*11;
    box[o]=p.centre[0]; box[o+1]=p.centre[1]; box[o+2]=p.extent[2]/2;
    box[o+3]=p.extent[0]; box[o+4]=p.extent[1]; box[o+5]=p.extent[2];
    box[o+6]=ok?conf:conf*0.40; box[o+7]=anim; box[o+8]=fresh; box[o+9]=0;
    box[o+10]=0;
    const s=n*4;
    sh[s]=p.centre[0]; sh[s+1]=p.centre[1];
    sh[s+2]=Math.max(p.extent[0],p.extent[1])*0.70*(0.45+0.55*anim);
    sh[s+3]=anim*(ok?1:0.55);
    n++;}
  if(n){
    gl.bindBuffer(gl.ARRAY_BUFFER,boxBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER,0,box.subarray(0,n*11));
    gl.bindBuffer(gl.ARRAY_BUFFER,shBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER,0,sh.subarray(0,n*4));}
  return n;}

// -------------------------------------------------------------------- frame
let prevT=performance.now(), lastText=0;
function frame_(now){
  const dt=Math.min(0.05,(now-prevT)/1000); prevT=now;
  // frame-rate independent easing: the same halving time whatever the monitor
  const k=1-Math.exp(-dt*11);
  yaw+=(tYaw-yaw)*k; pitch+=(tPitch-pitch)*k; dist+=(tDist-dist)*k;

  const tf=Math.max(0,Math.min(D.frames-1,videoTime(now)*D.fps));
  const w=cv.clientWidth, h=cv.clientHeight, dpr=Math.min(2,devicePixelRatio||1);
  if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){
    cv.width=Math.round(w*dpr); cv.height=Math.round(h*dpr);}
  gl.viewport(0,0,cv.width,cv.height);
  gl.clearColor(BG[0],BG[1],BG[2],1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);

  const sway=Math.sin(now/9000)*0.075;
  const cp=Math.cos(pitch), sp=Math.sin(pitch);
  const eye=[centre[0]+dist*cp*Math.sin(yaw+sway),
             centre[1]+dist*cp*Math.cos(yaw+sway),
             centre[2]+dist*sp];
  const VP=mul(perspective(0.86,Math.max(0.2,w/h),0.02,60),
               lookAt(eye,centre,[0,0,1]));
  const fade=dist*3.3;

  gl.depthMask(true);
  gl.useProgram(G);
  gl.uniformMatrix4fv(uG.uVP,false,VP);
  gl.uniform3fv(uG.uSoil,SOIL); gl.uniform3fv(uG.uSoilD,SOIL_D);
  gl.uniform3fv(uG.uSoilL,SOIL_L); gl.uniform3fv(uG.uBg,BG);
  gl.uniform3fv(uG.uEye,eye); gl.uniform1f(uG.uFade,fade);
  gl.uniform3fv(uG.uField,[centre[0],centre[1],span*1.9+0.85]);
  gl.bindVertexArray(gndVao);
  gl.drawArrays(gl.TRIANGLES,0,6);

  gl.depthMask(false);
  if(ribN>1){
    gl.useProgram(R);
    gl.uniformMatrix4fv(uR.uVP,false,VP);
    gl.uniform3fv(uR.uAccent,ACCENT);
    gl.uniform1f(uR.uProg,D.frames>1?tf/(D.frames-1):1);
    gl.bindVertexArray(ribVao);
    gl.drawArrays(gl.TRIANGLE_STRIP,0,ribN);}

  const n=fillBoxes(tf);
  if(n){
    gl.useProgram(S);
    gl.uniformMatrix4fv(uS.uVP,false,VP);
    gl.uniform3fv(uS.uAccent,ACCENT);
    gl.uniform3fv(uS.uLeaf,LEAF); gl.uniform3fv(uS.uLeafLo,LEAF_LO);
    gl.bindVertexArray(shVao);
    gl.drawArraysInstanced(gl.TRIANGLES,0,6,n);}

  gl.depthMask(true);
  if(n){
    gl.useProgram(H);
    gl.uniformMatrix4fv(uH.uVP,false,VP);
    gl.uniform3fv(uH.uEye,eye);
    gl.uniform3fv(uH.uLeaf,LEAF); gl.uniform3fv(uH.uLeafHi,LEAF_HI);
    gl.uniform3fv(uH.uLeafLo,LEAF_LO); gl.uniform3fv(uH.uDim,DIM);
    gl.uniform3fv(uH.uBg,BG); gl.uniform1f(uH.uFade,fade);
    gl.bindVertexArray(domeVao);
    gl.drawArraysInstanced(gl.TRIANGLES,0,DOME_N,n);}

  const m=fillRig(tf);
  gl.useProgram(P);
  gl.uniformMatrix4fv(uP.uVP,false,VP);
  gl.uniform3fv(uP.uEye,eye);
  gl.uniform3fv(uP.uAccent,ACCENT);
  gl.uniform3fv(uP.uDim,DIM);
  gl.uniform3fv(uP.uBg,BG);
  gl.uniform1f(uP.uFade,fade);
  gl.uniform1f(uP.uRim,0.0090);
  gl.bindVertexArray(rigVao);
  gl.drawArraysInstanced(gl.TRIANGLES,0,36,m);

  gl.depthMask(false);
  if(n){
    gl.bindVertexArray(boxVao);
    gl.drawArraysInstanced(gl.TRIANGLES,0,36,n);}
  gl.bindVertexArray(null);

  drawOverlay(tf);
  // text, unlike pixels, costs a layout pass; eight updates a second is enough
  // to read and cheap enough to ignore
  if(now-lastText>120){
    lastText=now;
    const fr=Math.floor(tf);
    vstate.textContent='frame '+fr+(D.detMap[fr]?' · detector':' · held');}
  requestAnimationFrame(frame_);}

loadScene(__START__);
requestAnimationFrame(frame_);
</script>
"""


def scene(d: dict, clip_b64: str, crop: str) -> dict:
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
    return {
        "crop": crop,
        "plants": plants,
        "byId": {p["id"]: {"confirmed": p["confirmed"]} for p in plants},
        "dets": dets,
        "track": [[round(c, 4) for c in q[:2]] for q in d["camera_track"]],
        "frames": d["clip"]["frames"],
        "fps": d["clip"]["fps"],
        "src": [640, 480],
        "min_obs": d["min_observations"],
        "clip": clip_b64,
        "start_s": d["clip"]["start_s"],
        "travel": d["clip"]["travel_frame_widths"],
        "parked": bool(d["clip"].get("parked", False)),
        "confirmed": conf_n,
        "fps_built": t["fps"],
        "rt": t["realtime_factor"],
    }


def first_moving(scenes: list[dict]) -> int:
    """Which clip to open on.

    Every window was reconstructed the same way by the same code and all of
    them stay in the rotation; this only picks the starting one. Three of the
    six cabbage windows are parked stretches that map one frame's worth of row,
    and opening on one of those shows a page whose whole subject is motion with
    nothing moving. The parked clips still say so in the readout when you reach
    them, which is the part that mattered: a demo that quietly drops its dull
    cases is not evidence that it works on an arbitrary clip.
    """
    for i, s in enumerate(scenes):
        if not s["parked"] and s["plants"]:
            return i
    return 0


def build(scenes: list[dict], crop: str, palette: dict) -> str:
    """Render the page. Everything the browser needs is inlined."""
    return (PAGE
            .replace("__DATA__", json.dumps(scenes, separators=(",", ":")))
            .replace("__PAL__", json.dumps(palette, separators=(",", ":")))
            .replace("__START__", str(first_moving(scenes)))
            .replace("__TITLE__", f"{crop} — coarse 3D field, built as the clip plays")
            .replace("__ACCENT__", palette["accent"]))


def load_palette(src_dir: Path) -> dict:
    """`palette.py`'s output if it has been run, the fallback if it has not."""
    p = src_dir / "palette.json"
    if not p.exists():
        print(f"  no {p.name}; using fallback colours "
              f"(run scripts/palette.py to measure them)")
        return dict(PALETTE)
    d = json.loads(p.read_text())
    return {k: d.get(k, PALETTE[k]) for k in PALETTE_KEYS}


def render(payload: dict, out: Path, crf: int = CRF,
           palette: dict | None = None, smooth_fps: int = SMOOTH_FPS) -> Path:
    """realtime.json (one window) or realtime_multi.json (several) -> one page.

    Importable, so realtime3d.py can call it directly and keep the whole thing
    a single command.
    """
    # resolved, so `--out docs/demo/...` can still be printed relative to the
    # repo at the end
    out = Path(out).resolve()
    windows = payload.get("windows", [payload])
    crop = windows[0]["crop"]
    scenes = []
    for i, d in enumerate(windows):
        video = REPO / d["clip"]["video"]
        if not video.exists():
            raise SystemExit(f"source clip missing: {video}")
        print(f"  clip {i + 1}/{len(windows)}: cutting "
              f"{d['clip']['seconds']:g}s from t={d['clip']['start_s']:g}s"
              + (f", interpolated to {smooth_fps} fps" if smooth_fps else ""))
        scenes.append(scene(d, encode_clip(video, d["clip"]["start_s"],
                                           d["clip"]["seconds"], crf, smooth_fps),
                            crop))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(scenes, crop, palette or dict(PALETTE)))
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
                    help="clip quality; higher is smaller (30 default)")
    ap.add_argument("--source-fps", action="store_true",
                    help="skip the frame interpolation and keep 15 fps footage")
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
    render(d, out, args.crf, load_palette(src.parent),
           0 if args.source_fps else SMOOTH_FPS)


if __name__ == "__main__":
    main()
