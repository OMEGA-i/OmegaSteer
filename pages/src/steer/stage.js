import * as T from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

export function prepareStudio(scene, renderer) {
  scene.background = new T.Color(0x152338);
  scene.fog = new T.FogExp2(0x19293c, .084);
  const env = new RoomEnvironment();
  const pmrem = new T.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(env,.06).texture;
  env.dispose();
  pmrem.dispose();
  scene.environmentIntensity=.48;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  const key=new T.DirectionalLight(0xfff4db,2.45);
  key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-2,right:2,bottom:-2,top:2,near:.1,far:16});
  key.shadow.mapSize.set(1024,1024);
  key.shadow.bias=-.00018;
  key.shadow.normalBias=.006;
  const rim=new T.DirectionalLight(0x73d8ff,3.8);
  rim.position.set(-2,2,-4);
  const pool=new T.PointLight(0x70eaff,12,9);
  scene.add(key,key.target,rim,pool,new T.HemisphereLight(0xf4fcff,0x5f8699,.6));
  const floor=new T.Mesh(new T.PlaneGeometry(100,100),new T.MeshStandardMaterial({color:0x18283b,roughness:.83,metalness:.19}));
  floor.rotation.x=-Math.PI/2;
  floor.position.y=-.005;
  floor.receiveShadow=true;
  scene.add(floor);
  const grid=new T.GridHelper(70,140,0x91b5ca,0x91b5ca);
  grid.material.transparent=true;
  grid.material.opacity=.26;
  grid.material.depthWrite=false;
  scene.add(grid);

  const mask=document.createElement("canvas");
  mask.width=mask.height=128;
  const ctx=mask.getContext("2d"),gradient=ctx.createRadialGradient(64,64,0,64,64,64);
  gradient.addColorStop(0,"#020711ee"); gradient.addColorStop(1,"#02071100");
  ctx.fillStyle=gradient;ctx.fillRect(0,0,128,128);
  const texture=new T.CanvasTexture(mask);
  const feet=[0,1].map(()=>{
    const foot=new T.Mesh(new T.PlaneGeometry(.56,.34),new T.MeshBasicMaterial({map:texture,transparent:true,depthWrite:false}));
    foot.rotation.x=-Math.PI/2;
    scene.add(foot);
    return foot;
  });
  return (center,left,right)=>{
    floor.position.set(Math.round(center.x),-.005,Math.round(center.z));
    grid.position.set(Math.round(center.x),0,Math.round(center.z));
    key.target.position.copy(center);
    key.position.copy(center).add(new T.Vector3(3,6,2));
    pool.position.copy(center).add(new T.Vector3(-1,2,-1));
    [left,right].forEach((link,i)=>{
      const p=link.position;
      feet[i].position.set(p.x+.04,.003,p.z);
      feet[i].material.opacity=T.MathUtils.clamp(1.15-p.y*5,.1,1);
    });
  };
}

export function finishRobot(model){
  model.traverse(o=>{
    if(!o.isMesh)return;
    o.castShadow=o.receiveShadow=true;
    const m=o.material;
    if(m.name.includes("ceramic")){
      m.color.set(0xd8e4eb);m.metalness=.41;m.roughness=.29;
    } else if(m.name.includes("G1")){
      const visor=m.name.includes("visor");
      m.color.set(visor?0x070c16:0x171f2a);m.roughness=visor?.13:.33;m.metalness=.5;
    }
  });
}
