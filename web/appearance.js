import * as THREE from 'three';
const cache=new Map();
const rotation=new THREE.Quaternion();
function quaternion(q){return new THREE.Quaternion(q[1],q[2],q[3],q[0])}
async function fetchAsset(name,binary=false){if(!/^[a-z0-9_.-]+$/i.test(name))throw Error('非法外观资源路径');const response=await fetch('/assets/'+name);if(!response.ok)throw Error('外观资源加载失败');return binary?response.arrayBuffer():response.json()}
export async function createAppearance(motion){
 if(!motion.appearance||!motion.body_positions||!motion.body_quaternions)throw Error('动作缺少真实外观位姿，请重新导出');
 let promise=cache.get(motion.appearance);
 if(!promise){promise=load(motion.appearance);cache.set(motion.appearance,promise);promise.catch(()=>cache.delete(motion.appearance))}
 const {spec,geometries}=await promise;
 if(spec.robot!==motion.robot||spec.xml_sha256!==motion.xml_sha256)throw Error('外观与动作 XML 不匹配');
 if(motion.body_positions.length!==motion.positions.length||motion.body_quaternions.length!==motion.positions.length)throw Error('外观帧数不一致');
 for(let i=0;i<motion.positions.length;i++){
  const p=motion.body_positions[i],q=motion.body_quaternions[i];
  if(p.length!==spec.body_count||q.length!==spec.body_count||p.some(v=>v.length!==3||v.some(x=>!Number.isFinite(x)))||q.some(v=>v.length!==4||v.some(x=>!Number.isFinite(x))||Math.abs(Math.hypot(...v)-1)>.001))throw Error('外观位姿无效');
 }
 const group=new THREE.Group();const bodies=Array.from({length:spec.body_count},()=>new THREE.Group());bodies.forEach(b=>group.add(b));
 for(const g of spec.geoms){
  const material=new THREE.MeshStandardMaterial({color:new THREE.Color(...g.rgba.slice(0,3)),roughness:Math.max(.2,1-g.shininess),metalness:Math.min(.65,g.specular),opacity:g.rgba[3],transparent:g.rgba[3]<1});
  const mesh=new THREE.Mesh(geometries.get(g),material);mesh.position.set(...g.position);mesh.quaternion.copy(quaternion(g.quaternion));bodies[g.body].add(mesh);
 }
 return {group,update(i,a){bodies.forEach((b,j)=>{b.position.set(...motion.body_positions[i][j]).lerp(new THREE.Vector3(...motion.body_positions[i+1][j]),a);b.quaternion.copy(quaternion(motion.body_quaternions[i][j]));rotation.copy(quaternion(motion.body_quaternions[i+1][j]));b.quaternion.slerp(rotation,a)})},dispose(){group.traverse(o=>o.material?.dispose())}};
}
async function load(name){
 const spec=await fetchAsset(name);const meshes=new Map();
 await Promise.all(Object.entries(spec.meshes).map(async([id,m])=>{const bytes=await fetchAsset(m.file,true);if(bytes.byteLength!==m.vertices*12+m.faces*12)throw Error('网格大小不匹配');const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(bytes,0,m.vertices*3),3));g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes,m.vertices*12,m.faces*3),1));g.computeVertexNormals();meshes.set(id,g)}));
 const geometries=new Map();
 for(const g of spec.geoms){let geometry;const s=g.size;
 switch(g.type){
 case 7:geometry=meshes.get(g.mesh);break;
 case 2:geometry=new THREE.SphereGeometry(s[0],24,16);break;
 case 3:geometry=new THREE.CapsuleGeometry(s[0],2*s[1],8,16);geometry.rotateX(Math.PI/2);break;
 case 4:geometry=new THREE.SphereGeometry(1,24,16);geometry.scale(...s);break;
 case 5:geometry=new THREE.CylinderGeometry(s[0],s[0],2*s[1],24);geometry.rotateX(Math.PI/2);break;
 case 6:geometry=new THREE.BoxGeometry(2*s[0],2*s[1],2*s[2]);break;
 default:throw Error('不支持的 XML 几何');
 }geometries.set(g,geometry)}
 return {spec,geometries};
}
