import {Matrix4,Quaternion,Vector3} from "three";

const F=366, N=30;
const ease=u=>u*u*u*(10+u*(-15+6*u));
const axis=new Vector3(0,0,1);
const mix=(a,b,w)=>a+(b-a)*w;

// The graph uses Y-up features, but the renderer receives Z-up world poses.
export function contextFrom(states,count=8) {
  const end=count-1;
  const history=states.slice((count-4)*F,count*F), local_history=new Float32Array(4*365);
  for(let i=0;i<4;i++){
    const k=i*F,j=i*365;
    history[k]-=states[end*F];
    history[k+2]-=states[end*F+2];
    const a=(count-4+Math.min(i,2))*F,b=a+F;
    const dx=states[b]-states[a],dz=states[b+2]-states[a+2];
    const c=states[a+3],s=states[a+4];
    local_history[j]=25*Math.atan2(c*states[b+4]-s*states[b+3],c*states[b+3]+s*states[b+4]);
    local_history[j+1]=25*(c*dx-s*dz);
    local_history[j+2]=25*(s*dx+c*dz);
    local_history[j+3]=history[k+1];
    local_history.set(history.subarray(k+5,k+F),j+4);
  }
  return {history,local_history};
}

function pose(){
  return {positions:new Float32Array(N*3),quaternions:new Float32Array(N*4),streaming:true};
}
export function interpolate(a,b,w,out=pose()){
  for(let i=0;i<N*3;i++)out.positions[i]=mix(a.positions[i],b.positions[i],w);
  for(let i=0;i<N*4;i+=4)Quaternion.slerpFlat(out.quaternions,i,a.quaternions,i,b.quaternions,i,w);
  return out;
}

export function planner(infer){
  let context={},previous,x=0,y=0,command=[0,0];
  const matrix=new Matrix4(),q=new Quaternion();
  return async ([vx,vy],release=8)=>{
    command=[vx,vy].map((v,i)=>command[i]+Math.max(-.5,Math.min(.5,v-command[i])));
    const {positions:p,matrices:r,forecast}=await infer(...command,context);
    if(!forecast)throw Error("STREAM_GRAPH");
    const frames=[];
    let dx=0,dy=0;
    for(let i=0;i<release;i++){
      const w=previous?ease(Math.min(1,i/7)):1;
      const k=i*N*3,old=k+(previous?.release||0)*N*3;
      if(previous){
        for(let j=0;j<F;j++){
          const origin=j===0||j===2?previous.forecast[(previous.release-1)*F+j]:0;
          forecast[i*F+j]=mix(previous.forecast[(i+previous.release)*F+j]-origin,forecast[i*F+j],w);
        }
      }
      const u=forecast[i*F+2],v=forecast[i*F];
      x+=u-dx;y+=v-dy;
      dx=u;dy=v;
      const frame=pose();
      for(let j=0;j<N;j++){
        const off=j*3;
        const relative=d=>mix(previous?previous.p[old+off+d]-previous.p[old+d]:0,p[k+off+d]-p[k+d],w);
        const a=relative(0),b=relative(1);
        frame.positions.set([x+a,y+b,forecast[i*F+1]+relative(2)],off);
        function rotation(arr,index){
          const m=index*3;
          matrix.set(...arr.subarray(m,m+3),0,...arr.subarray(m+3,m+6),0,...arr.subarray(m+6,m+9),0,0,0,0,1);
          return new Quaternion().setFromRotationMatrix(matrix).normalize();
        }
        q.copy(rotation(r,k+off));
        if(previous)q.slerp(rotation(previous.r,old+off),1-w);
        q.toArray(frame.quaternions,j*4);
      }
      frames.push(frame);
    }
    context=contextFrom(forecast,release);
    previous={p,r,forecast,release};
    return frames;
  };
}

export function keyboardCommand(keys){
  const axis=(positive,negative)=>Number(keys.has(positive))-Number(keys.has(negative));
  return [axis("w","s")*(keys.has("s")?.45:1),axis("a","d")*.55,axis("q","e")];
}

// Integrate yaw at display time so buffered predictions also follow the current heading.
export function egoFrame(){
  let heading=0,x=0,y=0,lastX=0,lastY=0;
  const yaw=new Quaternion(),q=new Quaternion();
  return (frame,turn,dt)=>{
    heading+=turn*dt;
    const c=Math.cos(heading),s=Math.sin(heading),p=frame.positions,r=frame.quaternions;
    const dx=p[0]-lastX,dy=p[1]-lastY;
    x+=c*dx-s*dy;y+=s*dx+c*dy;
    lastX=p[0];lastY=p[1];
    yaw.setFromAxisAngle(axis,heading);
    for(let i=0;i<N;i++){
      const k=i*3,a=p[k]-lastX,b=p[k+1]-lastY;
      p[k]=x+c*a-s*b;p[k+1]=y+s*a+c*b;
      q.fromArray(r,i*4).premultiply(yaw).toArray(r,i*4);
    }
    return frame;
  };
}

export function stream(infer,input,draw,stats,fail){
  const steer=egoFrame(),step=planner(infer),queue=[],out=pose();
  let batch=8, rounds=0, budget=200;
  let closed=false,busy=false,raf,last=0,elapsed=0;
  async function fill(){
    busy=true;
    try{
      const start=performance.now();
      const frames=await step(input(),batch);
      // Ignore shader warmup. Budget for a slow prediction without retaining the whole clip.
      const ms=performance.now()-start;
      if(++rounds>1){
        budget=Math.max(ms,budget*.85+ms*.15);
        batch=Math.min(24,Math.max(8,Math.ceil((budget+100)/40)));
      }
      if(closed)return;
      queue.push(...frames);
      stats(Math.round(performance.now()-start),queue.length);
    }catch(e){if(!closed)fail(e)}
    finally{busy=false}
  }
  function tick(now){
    if(closed)return;
    if(!busy&&queue.length<=batch)void fill();
    if(queue.length){
      const dt=Math.min(60,now-last);
      elapsed+=dt;
      while(elapsed>=40&&queue.length>1){queue.shift();elapsed-=40}
      if(queue.length===1)elapsed=0;
      draw(steer(interpolate(queue[0],queue[1]||queue[0],elapsed/40,out),input()[2],dt/1000));
    }
    last=now;
    raf=requestAnimationFrame(tick);
  }
  raf=requestAnimationFrame(tick);
  return ()=>{closed=true;cancelAnimationFrame(raf)};
}

// Classify the commanded velocity, independent of the camera and playback.
export function commandDirection(forward,left,yaw=0){
  if(yaw) return yaw>0?"turnLeft":"turnRight";
  if(Math.hypot(forward,left)<0.06) return "idle";
  const slope=Math.tan(Math.PI/12); // Within 15 degrees of an axis.
  if(Math.abs(left)<=Math.abs(forward)*slope) return forward>0?"forward":"backward";
  if(Math.abs(forward)<=Math.abs(left)*slope) return left>0?"left":"right";
  if(forward>0) return left>0?"frontLeft":"frontRight";
  return left>0?"backLeft":"backRight";
}
