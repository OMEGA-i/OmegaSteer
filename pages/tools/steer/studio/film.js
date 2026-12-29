import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
const {joints,clips}=await (await fetch('/clips.json')).json();
if(location.search==="?inter"){const font=new FontFace("Inter","url(/inter.woff2)",{weight:"100 900"});document.fonts.add(await font.load());}
const W=1920,H=1080,pi=Math.PI, V=T.Vector3;
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(W,H);renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
const gl=renderer.getContext();console.log(gl.getParameter(gl.RENDERER))
const scene=new T.Scene(),camera=new T.PerspectiveCamera(32,W/H,.03,90);
scene.background=new T.Color(0x172436);scene.fog=new T.FogExp2(0x19293c,.084);
scene.environment=new T.PMREMGenerator(renderer).fromScene(new RoomEnvironment(),.06).texture;
scene.environmentIntensity=.48;
const model=(await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync('/g1.glb')).scene;
scene.add(model);
model.traverse(o=>{if(!o.isMesh)return;o.castShadow=o.receiveShadow=true;const m=o.material;
if(m.name.includes("ceramic")){m.color.set(0xd8e4eb);m.metalness=.41;m.roughness=.29}
else{m.color.set(m.name.includes("visor")?0x070c16:0x171f2a);m.roughness=m.name.includes("visor")?.13:.33;m.metalness=.5}});
const links=joints.map(n=>model.getObjectByName(n));
const key=new T.DirectionalLight(0xfff4db,2.45);key.position.set(4,8,3);key.castShadow=true;
Object.assign(key.shadow.camera,{left:-4,right:4,bottom:-4,top:4,near:.1,far:22});key.shadow.mapSize.set(2048,2048);key.shadow.bias=-.00018;key.shadow.normalBias=.008;
scene.add(key,key.target,new T.HemisphereLight(0xf4fcff,0x5f8699,.6));
const rim=new T.DirectionalLight(0x73d8ff,3.8);rim.position.set(-2,2,-4);scene.add(rim);
const floor=new T.Mesh(new T.PlaneGeometry(110,110),new T.MeshStandardMaterial({color:0x263546,roughness:.83,metalness:.19}));
floor.rotation.x=-pi/2;floor.receiveShadow=true;floor.position.y=-.005;scene.add(floor);
const grid=new T.GridHelper(70,140,0xabcfe2,0x90b3d3);grid.position.y=.002;grid.material.opacity=.25;grid.material.color.set(0xb3dafa);grid.material.transparent=true;scene.add(grid);

const marks=[];
for(let x=-6;x<9;x++)for(let z=-6;z<=6;z++)for(const [a,b] of [[.036,.003],[.003,.036]]){
 marks.push(x-a,.002,z-b,x+a,.002,z-b,x+a,.002,z+b,x-a,.002,z-b,x+a,.002,z+b,x-a,.002,z+b)
}
const geometry=new T.BufferGeometry();geometry.setAttribute("position",new T.Float32BufferAttribute(marks,3));
scene.add(new T.Mesh(geometry,new T.MeshBasicMaterial({color:0xb7e8fe,side:T.DoubleSide,transparent:true,opacity:.4})));
const spot=new T.PointLight(0x70eaff,12,9);spot.position.set(1,3,-2);scene.add(spot);
const canvas=(w,h)=>{let c=document.createElement('canvas');c.width=w;c.height=h;return c};
const shadow=canvas(128,128),sh=shadow.getContext('2d'),grad=sh.createRadialGradient(64,64,0,64,64,64);
grad.addColorStop(0,'#020711df');grad.addColorStop(1,'#02071100');sh.fillStyle=grad;sh.fillRect(0,0,128,128);
const feet=[6,12].map(()=>{const f=new T.Mesh(new T.PlaneGeometry(.53,.31),new T.MeshBasicMaterial({map:new T.CanvasTexture(shadow),transparent:true,depthWrite:false}));f.rotation.x=-pi/2;scene.add(f);return f});
const rot=new T.Quaternion().setFromAxisAngle(new V(1,0,0),-pi/2),inv=rot.clone().invert();
function quat(a){return new T.Quaternion().setFromRotationMatrix(new T.Matrix4().set(...a[0],0,...a[1],0,...a[2],0,0,0,0,1)).normalize()}
for(const clip of clips){
 clip.q=clip.rotations.map(frame=>frame.map(quat));
 clip.p=clip.positions.map(frame=>frame.map(([x,y,z])=>new V(x,z,-y)));
 const path=new T.CatmullRomCurve3(clip.p.map(p=>new V(p[0].x,.006,p[0].z)));
 clip.line=new T.Mesh(new T.TubeGeometry(path,120,.009,6,false),new T.MeshBasicMaterial({color:0x49f6d7}));
 scene.add(clip.line)
}
const out=canvas(W,H),c=out.getContext('2d'),white='#f1f6ff',mint='#65f1d3',grey='#a9bbc9';
function label(t,x,y,size,color=white,weight=500,align='left',mono=false){c.fillStyle=color;c.font=weight+' '+size+'px '+(mono?'Consolas, monospace':'Inter, Arial, sans-serif');c.textAlign=align;c.fillText(t,x,y)}
function line(x,y,X,Y,col,w=1){c.strokeStyle=col;c.lineWidth=w;c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.stroke()}
function disk(x,y,r,col,w=0){c.beginPath();c.arc(x,y,r,0,2*pi);if(w){c.strokeStyle=col;c.lineWidth=w;c.stroke()}else{c.fillStyle=col;c.fill()}}
const names=['Forward','Diagonal','Sidestep','Reverse','Jog'];
function hud(k,t,clip,idx){
 const [vx,vy]=clip.velocity;
 const fade=c.createLinearGradient(0,0,W,0);fade.addColorStop(0,'#060f1dfc');fade.addColorStop(.25,'#091321ea');fade.addColorStop(.58,'#0a142100');fade.addColorStop(1,'#020e182b');
 c.fillStyle=fade;c.fillRect(0,0,W,H);
 const v=c.createLinearGradient(0,0,0,H);v.addColorStop(0,'#07121f99');v.addColorStop(.22,'#07121f00');v.addColorStop(.75,'#07121f00');v.addColorStop(1,'#030a14da');c.fillStyle=v;c.fillRect(0,0,W,H);
 label('OMEGA',82,88,36,white,760);line(250,57,250,91,'#748298',2);label('Motion Studio',278,86,30,grey);
 label('Ω-STEER   /   25 Hz',1830,85,26,white,500,'right',true);
 label('0'+(k+1)+'     /     VELOCITY COMMAND',86,198,22,mint,600,'left',true);
 label(names[k],79,300,96,white,590);
 let X=250,Y=526,R=150;
 disk(X,Y,R,'#102134cb');
 for(let i=0;i<72;i++){let a=i*pi/36,b=R-(i%6?5:13);line(X+b*Math.cos(a),Y+b*Math.sin(a),X+R*Math.cos(a),Y+R*Math.sin(a),i%6?'#547080':'#b0c2d4',2)}
 disk(X,Y,70,'#364e62',1.5);line(X-130,Y,X+130,Y,'#456174');line(X,Y-130,X,Y+130,'#456174');
 const s=1-Math.pow(1-Math.min(1,t*8),3);
 const a=X-vy*70*s,b=Y-vx*70*s;
 line(X,Y,a,b,mint,5);disk(X,Y,5,white);disk(a,b,30,'#5de4d533');disk(a,b,18,mint);disk(a,b,7,'#0b2336');
 label('FWD',X,Y-166,19,grey,500,'center',true);
 label('Forward',88,755,24,grey);label('Left',315,755,24,grey);
 label(vx.toFixed(2),85,815,52,white,540);label(vy.toFixed(2),313,815,52,white,540);label('m/s',480,810,24,grey);
 label('Root speed',88,879,22,grey);label('m/s',532,879,22,grey,500,'right');
 const speed=clip.p.slice(1).map((p,i)=>Math.hypot(p[0].x-clip.p[i][0].x,p[0].z-clip.p[i][0].z)*25);
 const coords=i=>[88+i*7.6,961-speed[i]*31];
 for(let i=1;i<speed.length;i++)line(...coords(i-1),...coords(i),i<=idx?mint:'#394e66',3);
 disk(...coords(Math.min(idx,58)),5,white);
 label('GENERATED REFERENCE',1830,949,22,grey,500,'right',true);
 for(let j=0;j<5;j++){let l=86+j*352;line(l,1013,l+340,1013,'#41546b',4);if(j<=k)line(l,1013,l+340*(j===k?t:1),1013,mint,5)}
}
window.shot=frame=>{
 const k=Math.floor(frame/72),t=frame%72/71,clip=clips[k],ft=Math.min(59,frame%72*25/30),i=Math.min(58,Math.floor(ft)),a=ft-i;
 links.forEach((link,j)=>{
  link.position.copy(clip.p[i][j]).lerp(clip.p[i+1][j],a);
  link.quaternion.copy(clip.q[i][j]).slerp(clip.q[i+1][j],a).premultiply(rot).multiply(inv)
 });
 feet.forEach((f,j)=>{let p=links[j?12:6].position;f.position.set(p.x+.04,.003,p.z);f.material.opacity=Math.max(.12,1.15-p.y*5)});
 clips.forEach(o=>o.line.visible=o===clip);clip.line.geometry.setDrawRange(0,Math.floor(t*120)*36);
 const pos=links[0].position,center=new V(0,.694,0);for(let j=-4;j<=4;j++){const q=clip.p[Math.max(0,Math.min(59,i+j))][0].clone().lerp(clip.p[Math.max(0,Math.min(59,i+j+1))][0],a);center.x+=q.x/9;center.z+=q.z/9};
 key.target.position.copy(center);key.position.copy(center).add(new V(3,6,2));
 spot.position.copy(center).add(new V(-1,2,-1));
 const az=[1.09,.52,-.27,1.27,1.66][k]+(t-.5)*[.44,-.46,.38,-.47,-.35][k];
 const dist=3.35+.11*Math.cos(pi*t);
 camera.position.copy(center).add(new V(Math.cos(az)*dist,[.53,.82,.24,.56,.12][k],Math.sin(az)*dist));
 camera.lookAt(center);camera.setViewOffset(W,H,-305,0,W,H);
 renderer.render(scene,camera);c.drawImage(renderer.domElement,0,0);hud(k,t,clip,Math.round(ft));
 return out.toDataURL('image/jpeg',.966).split(',')[1]
}
