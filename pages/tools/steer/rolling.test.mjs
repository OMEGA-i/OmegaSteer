import test from "node:test";
import assert from "node:assert/strict";
import {contextFrom,planner,egoFrame,keyboardCommand,commandDirection} from "../../src/steer/rolling.js";

test("rolling state recenters the last four committed frames",()=>{
  const states=new Float32Array(60*366);
  for(let i=0;i<60;i++){
    states.set([0,.8,i*.04,1,0,i],i*366);
  }
  for(const count of [8,14,24]){
    const {history,local_history}=contextFrom(states,count);
    assert.equal(history[3*366+2],0);
    assert.equal(history[5],count-4);
    assert.equal(local_history[3*365+4],count-1);
    assert.ok(Math.abs(local_history[2]-1)<1e-5);
  }
});

test("changing the release length retains previous state and world displacement",async()=>{
  const step=planner(async(vx,vy,context)=>{
    const forecast=new Float32Array(60*366);
    const positions=new Float32Array(60*90),matrices=new Float32Array(60*270);
    for(let i=0;i<60;i++){
      forecast.set([0,.8,(i+1)*.04,1,0],i*366);
      for(let j=0;j<30;j++)matrices.set([1,0,0,0,1,0,0,0,1],(i*30+j)*9);
    }
    if(context.history)assert.equal(context.history.length,1464);
    return {forecast,positions,matrices};
  });
  let i=0;
  for(const n of [8,16,24,8]){
    const frames=await step([1,0,0],n);
    assert.equal(frames.length,n);
    for(const f of frames)assert.ok(Math.abs(f.positions[0]-(++i)*.04)<1e-5);
  }
});

test("ego controls follow a quarter turn in either direction",()=>{
  const input=k=>keyboardCommand(new Set(k));
  assert.deepEqual(input("w"),[1,0,0]);
  assert.deepEqual(input("s"),[-.45,0,0]);
  assert.deepEqual(input("a"),[0,.55,0]);
  assert.deepEqual(input("d"),[0,-.55,0]);
  assert.deepEqual(input("wasdqe"),[0,0,0]);
  const make=(x,y)=>({positions:Float32Array.of(x,y,0,...Array(87).fill(0)),quaternions:new Float32Array(120)});
  for(const key of ["q","e"]){
    const steer=egoFrame(),sign=key==="q"?1:-1;
    steer(make(2,0),0,0);
    for(let i=0;i<50;i++)steer(make(2,0),input(key)[2],Math.PI/100);
    assert.deepEqual([...steer(make(3,0),0,.04).positions.slice(0,2)],[2,sign]);
    assert.deepEqual([...steer(make(3,1),0,.04).positions.slice(0,2)],[2-sign,sign]);
  }
});

test("ego command heading handles center, axis drift, all quadrants and yaw",()=>{
  for(const [f,l,key] of [[0,0,"idle"],[.03,-.02,"idle"],[.8,.02,"forward"],[-1,.1,"backward"],
    [.01,.8,"left"],[-.02,-.8,"right"],[.8,.25,"frontLeft"],[1,-1,"frontRight"],
    [-1,1,"backLeft"],[-1,-1,"backRight"]]) assert.equal(commandDirection(f,l),key);
  assert.equal(commandDirection(1,0,1),"turnLeft");
  assert.equal(commandDirection(0,0,-1),"turnRight");
});
