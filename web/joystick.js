// Input only; no global key interception while editing UI fields.
export function installJoystick(pad,onChange){
 const keys=new Set(),knob=pad.querySelector('.knob');let pointer=null;
 function emit(x,y){const norm=Math.max(1,Math.hypot(x,y));x/=norm;y/=norm;knob.style.transform=`translate(${x*65}px,${y*65}px)`;onChange(-y*2,-x*2,.6*(Number(keys.has('KeyQ'))-Number(keys.has('KeyE'))))}
 function keyboard(){emit(Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft')),Number(keys.has('KeyS')||keys.has('ArrowDown'))-Number(keys.has('KeyW')||keys.has('ArrowUp')))}
 const allowed=new Set(['KeyQ','KeyE','KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight']);
 addEventListener('keydown',e=>{if(!allowed.has(e.code)||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName))return;e.preventDefault();keys.add(e.code);keyboard()});
 addEventListener('keyup',e=>{if(keys.delete(e.code)){e.preventDefault();keyboard()}});
 const reset=()=>{keys.clear();pointer=null;emit(0,0)};addEventListener('blur',reset);document.addEventListener('visibilitychange',()=>{if(document.hidden)reset()});
 function move(e){const r=pad.getBoundingClientRect();emit((e.clientX-r.left-r.width/2)/65,(e.clientY-r.top-r.height/2)/65)}
 pad.onpointerdown=e=>{pointer=e.pointerId;pad.setPointerCapture(pointer);move(e)};pad.onpointermove=e=>{if(pointer===e.pointerId)move(e)};pad.onpointerup=pad.onpointercancel=pad.onlostpointercapture=reset;
 return reset;
}
