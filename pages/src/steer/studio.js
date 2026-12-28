import { createScene, createVideoScene } from "./scene";

import {stream,keyboardCommand,commandDirection} from "./rolling";
export async function mountSteer(host) {
  const get = (key) => host.querySelector("[data-" + key + "]");
  const zh = host.dataset.lang === "zh";
  const t = (en, cn) => (zh ? cn : en);
  function engine(provider,activity){
    const panel=get("inference");
    if(panel.dataset.inference===provider && get("activity").textContent===activity)return;
    panel.dataset.inference=provider;
    get("provider").textContent=provider==="CPU"?"CPU · WASM":provider||"—";
    get("activity").textContent=activity;
  }
  const preparing=()=>engine(generate?.backend||"",generate?t("Starting inference","启动推理"):t("Checking WebGPU…","检测 WebGPU…"));
  function loadingEngine(stage){
    if(stage==="cpu"||stage==="gpu"){
      engine(stage==="cpu"?"CPU":"WebGPU",t("Loading model…","正在加载模型…"));
      return true;
    }
    if(stage==="compile")engine(get("inference").dataset.inference,t("Compiling model…","正在编译模型…"));
    return false;
  }
  const status = get("status"),
    vx = get("vx"),
    vy = get("vy"),
    pad = get("pad"),
    preset = get("preset");
  const play = get("play"),
    slider = get("frame"),
    clock = get("time"),
    run = get("run"),
    mode = get("mode");
  let live = host.dataset.model;
  let manifest,
    scene,
    generate,
    currentFrame = 36,
    playing = false,
    timer = 0,
    generation = 0;
  const showStatus = (message) => {
    status.textContent = message;
  };
  const body=get("body"), second=get("a3");
  let recordedId="", activeAvatar, failedClip;
  function syncBody(){
    const a3=body.value==="a3" && Boolean(recordedId);
    host.dataset.bodyActive=a3?"a3":"g1";
    const clip=a3?recordedId:null;
    if(scene?.setAvatar && clip!==activeAvatar){
      activeAvatar=clip;failedClip=null;
      scene.setAvatar(clip).catch(()=>{if(activeAvatar===clip){failedClip=clip;syncBody();}});
    }
    const useVideo=a3&&(!scene?.interactive||failedClip===clip);
    second.hidden=!useVideo;
    get("retarget").hidden=!a3;
    get("camera-row").hidden=useVideo||!scene?.interactive;
    host.querySelector(".telemetry").hidden=a3;
    host.querySelector(".line-key").style.visibility=a3?"hidden":"visible";
    get("body-name").textContent=a3?"AGIBOT A3":"Unitree G1";
    if(!useVideo)return;
    if(second.dataset.clip!==recordedId){
      second.dataset.clip=recordedId;
      second.src=import.meta.env.BASE_URL+"steer/a3/"+recordedId+(matchMedia("(max-width:720px)").matches?"-720":"")+".mp4";
    }else if(second.readyState>=1 && Math.abs(second.currentTime-currentFrame/25)>.01){
      second.currentTime=currentFrame/25;
    }
  }
  second.onloadedmetadata=syncBody;
  body.onchange=syncBody;
  let speeds=[];
  function speedPlot(positions){
    const stride=manifest.jointNames.length*3;
    speeds=Array.from({length:positions.length/stride},(_,i)=>{
      const k=Math.max(1,i)*stride;
      return 25*Math.hypot(positions[k]-positions[k-stride],positions[k+1]-positions[k-stride+1]);
    });
    const max=Math.max(1,...speeds);
    const coords=speeds.map((v,i)=>[4+i*272/(speeds.length-1),47-v*42/max]);
    get("speed-line").setAttribute("d","M"+coords.map(c=>c.join(" ")).join("L"));
    return coords;
  }
  let speedPoints=[];
  const cameraButtons=host.querySelectorAll("[data-angle]");
  cameraButtons.forEach(b=>b.onclick=()=>{
    scene?.setAngle?.(b.dataset.angle);
    cameraButtons.forEach(other=>other.setAttribute("aria-pressed",String(other===b)));
  });
  const setFrame = (frame) => {
    currentFrame = frame;
    slider.value = String(frame);
    clock.textContent = (frame / 25).toFixed(2) + " s";
    if(speedPoints[frame]){
      const [x,y]=speedPoints[frame];
      get("speed-point").setAttribute("cx",x);
      get("speed-point").setAttribute("cy",y);
      get("speed").textContent=speeds[frame].toFixed(2)+" m/s";
    }
    scene?.draw(frame);
    syncBody();
  };
  const stop = () => {
    playing = false;
    cancelAnimationFrame(timer);
    play.textContent = t("Play", "播放");
    play.setAttribute("aria-pressed", "false");
  };
  function start() {
    if (playing) {
      stop();
      return;
    }
    if (currentFrame === 59) setFrame(0);
    playing = true;
    play.textContent = t("Pause", "暂停");
    play.setAttribute("aria-pressed", "true");
    const start = performance.now() - currentFrame * 40;
    const tick = (now) => {
      const next = Math.min(59, Math.floor((now - start) / 40));
      if (next !== currentFrame) setFrame(next);
      if (next === 59) stop();
      else timer = requestAnimationFrame(tick);
    };
    timer = requestAnimationFrame(tick);
  }
  const labels={
    idle:t("Idle","静止"),forward:t("Forward","前进"),backward:t("Backward","后退"),
    left:t("Left","左移"),right:t("Right","右移"),
    frontLeft:t("Front left","左前方"),frontRight:t("Front right","右前方"),
    backLeft:t("Back left","左后方"),backRight:t("Back right","右后方"),
    turnLeft:t("Turn left","左转"),turnRight:t("Turn right","右转")
  };
  function direction(){
    const key=commandDirection(+vx.value,+vy.value,touchTurn||turn);
    if(get("direction").textContent!==labels[key]) get("direction").textContent=labels[key];
  }
  get("guide").onchange=()=>get("view").dispatchEvent(new Event("guidechange"));
  function syncPad() {
    const x = Number(vx.value) || 0,
      y = Number(vy.value) || 0;
    pad.firstElementChild.style.left = 50 - 21 * y + "%";
    pad.firstElementChild.style.top = 50 - 21 * x + "%";
    get("vector").setAttribute("x2",50-21*y);
    get("vector").setAttribute("y2",50-21*x);
    direction();
    const match = manifest?.samples.find(
      (s) => s.velocity[0] === x && s.velocity[1] === y,
    );
    preset.value = match?.id || "";
  }
  function point(event) {
    const r = pad.getBoundingClientRect();
    const x = (0.5 - (event.clientY - r.top) / r.height) * 4,
      y = (0.5 - (event.clientX - r.left) / r.width) * 4;
    const radius = Math.hypot(x,y);
    const factor = radius < 0.06 ? Infinity : Math.max(1, radius / 2);
    vx.value = (x / factor).toFixed(2);
    vy.value = (y / factor).toFixed(2);
    syncPad();
  }
  pad.onpointerdown = (e) => {
    pad.setPointerCapture(e.pointerId);
    point(e);
  };
  pad.onpointermove = (e) => {
    if (pad.hasPointerCapture(e.pointerId)) point(e);
  };
  vx.oninput = vy.oninput = syncPad;
  function controls(ready) {
    get("stream").disabled=!ready||!scene?.interactive;
    preset.disabled = !ready;
    run.disabled = !ready;
    play.disabled = !ready;
    slider.disabled = !ready;
  }
  function publishReference(motion, velocity, origin) {
    host.dispatchEvent(
      new CustomEvent("omega:reference", {
        bubbles: true,
        detail: {
          positions: motion.positions,
          rotations: motion.quaternions || motion.matrices,
          rotationFormat: motion.quaternions ? "xyzw" : "matrix3",
          names: manifest.jointNames,
          velocity,
          fps: 25,
          xmlSha256: manifest.xmlSha256,
          origin,
        },
      }),
    );
  }
  let hasReadyGpu = false;
  async function detectGpuReady() {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu) return false;
    for (const opts of [
      { powerPreference: "high-performance" },
      undefined,
      { featureLevel: "compatibility", powerPreference: "high-performance" },
      { featureLevel: "compatibility" },
    ]) {
      const adapter = await gpu.requestAdapter(opts).catch(() => null);
      if (adapter && !adapter.isFallbackAdapter) return true;
    }
    return false;
  }
  void detectGpuReady().then((ok) => {
    hasReadyGpu = ok;
    if (!running && !generate) {
      engine(
        ok ? "WebGPU" : "",
        ok ? t("Replay · WebGPU ready", "预录回放 · WebGPU 就绪") : t("Replay · No inference", "预录回放 · 未运行推理")
      );
    }
  });
  async function replay(sample, initial = false) {
    engine(
      generate?.backend || (hasReadyGpu ? "WebGPU" : ""),
      hasReadyGpu ? t("Replay · WebGPU ready", "预录回放 · WebGPU 就绪") : t("Replay · No inference", "预录回放 · 未运行推理")
    );
    const request = ++generation;
    stop();
    controls(false);
    try {
      const count = sample.frames * manifest.jointNames.length;
      async function read(suffix, components, scale) {
        const response = await fetch(import.meta.env.BASE_URL+"steer/" + sample.id + suffix);
        if (!response.ok) throw new Error("REPLAY");
        const buffer = await response.arrayBuffer();
        if (buffer.byteLength !== count * components * 2)
          throw new Error("LENGTH");
        const view = new DataView(buffer);
        return Float32Array.from(
          { length: count * components },
          (_, i) => view.getInt16(2 * i, true) / scale,
        );
      }
      const [positions, quaternions] = await Promise.all([
        read(".bin", 3, 1000),
        read(".quat", 4, 32767),
      ]);
      if (request !== generation) return;
      scene.setMotion(
        { positions, quaternions },
        sample.frames,
        sample.velocity,
        sample.id,
      );
      activeAvatar=undefined;recordedId=sample.id;body.options[1].disabled=false;
      speedPoints=speedPlot(positions);
      setFrame(initial ? 36 : 0);
      publishReference({ positions, quaternions }, sample.velocity, "replay");
      mode.textContent = scene.interactive
        ? t("Pre-generated motion", "预生成动作")
        : t("G1 video replay · 3D unavailable", "G1 视频回放 · 3D 不可用");
      const command = sample.velocity.join(" / ") + " m/s";
      showStatus(t("Recorded command · ", "预录指令 · ") + command);
    } finally {
      if (request === generation) controls(true);
    }
  }
  const replayError = () =>
    showStatus(
      t(
        "The sample could not be loaded. Select it to retry.",
        "样例加载失败。请重新选择以重试。",
      ),
    );
  preset.onchange = () => {
    const s = manifest?.samples.find((s) => s.id === preset.value);
    if (!s) return;
    [vx.value, vy.value] = s.velocity.map(n=>n.toFixed(2));
    syncPad();
    replay(s).catch(replayError);
  };
  slider.oninput = () => {
    stop();
    setFrame(Number(slider.value));
  };
  play.onclick = start;
  get("follow").onclick = () => {
    const enabled = get("follow").getAttribute("aria-pressed") !== "true";
    scene?.setFollowing?.(enabled);
    get("follow").setAttribute("aria-pressed",String(enabled));
  };
  get("reset-camera").onclick = () => scene?.reset();
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  const button=get("stream"),keys=new Set();
  let loading;
  let running=false,dispose,turn=0,touchTurn=0,epoch=0;
  function neutral(){
    keys.clear();turn=touchTurn=0;
    if(running){vx.value=vy.value="0";syncPad()}
  }
  function finish(){
    if(!running)return;
    neutral();running=false;epoch++;dispose?.();dispose=null;
    delete host.dataset.running;
    button.textContent=t("Start streaming","开始连续控制");
    vx.readOnly=vy.readOnly=false;
    preset.value="idle";
    replay(manifest.samples.find(s=>s.id==="idle")).catch(replayError);
  }
  function keyInput(){
    const [forward,left,yaw]=keyboardCommand(keys);
    if(keys.has("w")||keys.has("s")||keys.has("a")||keys.has("d")||!pad.matches(":active")){
      vx.value=String(forward);vy.value=String(left);syncPad();
    }
    turn=yaw;direction();
  }
  for(const event of ["keydown","keyup"])window.addEventListener(event,e=>{
    const k=e.key.toLowerCase();
    if(!running||e.ctrlKey||e.metaKey||e.altKey||!["w","a","s","d","q","e"].includes(k))return;
    e.preventDefault();if(event==="keydown")keys.add(k);else keys.delete(k);
    keyInput();
  });
  pad.onlostpointercapture=()=>{if(running){vx.value=vy.value="0";syncPad()}};
  for(const b of host.querySelectorAll("[data-turn]")){
    b.onpointerdown=e=>{if(!running)return;b.setPointerCapture(e.pointerId);touchTurn=Number(b.dataset.turn);direction()};
    b.onlostpointercapture=()=>{touchTurn=0;direction()};
  }
  window.addEventListener("blur",neutral);
  window.addEventListener("pagehide",finish);
  document.addEventListener("visibilitychange",()=>{if(document.hidden)finish()});
  button.onclick=async()=>{
    if(running){finish();return}
    const id=++epoch;
    running=true;stop();neutral();
    host.querySelector(".recordings").open=false;
    button.textContent=t("Stop streaming","结束连续控制");
    host.dataset.running="true";
    vx.readOnly=vy.readOnly=true;
    body.value="g1";recordedId="";syncBody();
    scene.setFollowing(true);get("follow").setAttribute("aria-pressed","true");
    host.querySelector(".stream-help").textContent=t("W / S forward and back · A / D sidestep · Q / E turn. Directions follow the robot, independent of the camera.","W / S 前进后退 · A / D 左右平移 · Q / E 左右转。方向以机器人自身为准，与镜头无关。");
    preparing();mode.textContent=t("Starting…","启动中…");
    showStatus(t("Starting the model…","正在启动模型…"));
    const fail=e=>{
      if(id!==epoch)return;
      console.error(e);generate?.close?.();generate=null;finish();
      mode.textContent=t("Replay","回放");
      get("stream").textContent=t("Retry streaming","重试连续控制");
      host.querySelector(".stream-help").textContent=t("Stream failed. ","连续推理失败。")+String(e.message||e).slice(0,180);
      host.querySelector(".recordings").open=true;
    };
    try{
      if(!generate){
        const {createGenerator}=await import("./infer");
        if(id!==epoch)return;
        const model=await (loading??=createGenerator(live,manifest.jointNames,(stage,n,total)=>{
          if(!running||loadingEngine(stage))return;
          if(running)showStatus(stage==="download"?t("Loading ","加载中 ")+(n/1048576).toFixed(1)+" / "+Math.ceil(total/1048576)+" MiB":t("Compiling…","编译中…"));
        }).finally(()=>{loading=null}));
        generate=model;
        if(id!==epoch)return;
      }
      engine(generate.backend,t("Generating first frames…","生成首批动作…"));
      speeds=Array(60).fill(0);
      let previous,prevTime=0;
      dispose=stream(generate,()=>[+vx.value,+vy.value,touchTurn||turn],pose=>{
        scene.showPose(pose);
        const now=performance.now(),p=pose.positions;
        if(!previous){scene.reset();previous=p.slice(0,2);prevTime=now}
        if(now-prevTime>=80){
          const speed=1000*Math.hypot(p[0]-previous[0],p[1]-previous[1])/(now-prevTime);
          previous=p.slice(0,2);prevTime=now;
          speeds.push(speed);if(speeds.length>60)speeds.shift();
          get("speed").textContent=speed.toFixed(2)+" m/s";
          get("speed-line").setAttribute("d","M"+speeds.map((v,i)=>[4+i*4.6,47-Math.min(43,v*20)].join(" ")).join("L"));
          get("speed-point").setAttribute("cx",4+(speeds.length-1)*4.6);
          get("speed-point").setAttribute("cy",47-Math.min(43,speed*20));
        }
      },(ms,n)=>{
        engine(generate.backend,t("Live inference","实时推理中"));
        mode.textContent=t("Live · ","实时 · ")+generate.backend;
        showStatus(ms+" ms · "+t("Buffer ","缓冲 ")+((n-1)/25).toFixed(2)+" s");
      },fail);
    }catch(e){fail(e)}
  };
  run.onclick = async () => {
    if (!vx.reportValidity() || !vy.reportValidity() || !vx.value || !vy.value)
      return;
    const x = Number(vx.value),
      y = Number(vy.value);
    const sample = manifest.samples.find(
      (s) => s.velocity[0] === x && s.velocity[1] === y,
    );
    if (!live) {
      if (sample) {
        await replay(sample).catch(replayError);
        return;
      }
      showStatus(
        t(
          "This command needs the on-device model. Choose one of the five recorded commands to inspect it.",
          "此指令需要端侧模型。请选择五组已记录指令之一查看回放。",
        ),
      );
      return;
    }
    const request = ++generation;
    stop();
    controls(false);
    preset.disabled = true;
    preparing();showStatus(t("Starting…","启动中…"));
    try {
      if (!generate) {
        const { createGenerator } = await import("./infer");
        generate = await createGenerator(
          live,
          manifest.jointNames,
          (stage, bytes, total) => {
            if(loadingEngine(stage))return;
            showStatus(
              stage === "download"
                ? t("Loading model ", "载入模型 ") +
                    Math.round((100 * bytes) / total) +
                    "%"
                : t("Compiling model…", "正在编译模型…"),
            );
          },
        );
      }
      showStatus(t("Generating motion on this device…", "正在此设备生成动作…"));
      engine(generate.backend,t("Generating motion…","正在生成动作…"));
      const motion = await generate(x, y);
      if (request !== generation) return;
      recordedId="";body.value="g1";body.options[1].disabled=true;
      scene.setMotion(motion, 60, [x, y]);
      speedPoints=speedPlot(motion.positions);
      publishReference(motion, [x, y], "live");
      setFrame(0);
      engine(generate.backend,t("Generated clip · Playback","生成完成 · 正在回放"));
      mode.textContent = t("Generated · ","已生成 · ")+generate.backend;
      showStatus(
        t("Generated motion reference", "已生成运动参考") +
          " · " +
          x +
          " / " +
          y +
          " m/s",
      );
      start();
    } catch {
      generate = null;
      await replay(sample || manifest.samples[0]);
      showStatus(
        t(
          "On-device generation unavailable. Showing a recorded sample for ",
          "设备现场生成不可用。当前显示预生成指令 ",
        ) +
          (sample || manifest.samples[0]).velocity.join(" / ") +
          " m/s.",
      );
    } finally {
      controls(true);
      preset.disabled = false;
    }
  };
  controls(false);
  try {
    const r = await fetch(import.meta.env.BASE_URL+"steer/samples.json");
    if (!r.ok) throw new Error("MANIFEST");
    manifest = await r.json();
    try {
      scene = await createScene(get("view"), manifest.jointNames);
    } catch {
      scene = createVideoScene(get("view"));
      get("camera-row").hidden=true;
      get("reset-camera").hidden = true;
      get("follow").hidden = true;
      live = "";
      run.textContent = t("Load command replay", "载入此指令的回放");
      get("view").setAttribute(
        "aria-label",
        t("G1 reference video replay", "G1 运动参考视频回放"),
      );
    }
    syncPad();
    await replay(manifest.samples[0], true);
  } catch {
    replayError();
    controls(false);
  }
}
