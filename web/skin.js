import * as THREE from 'three';
const matrix=a=>new THREE.Matrix4().set(...a.flat());
const rotation=a=>matrix([[...a[0],0],[...a[1],0],[...a[2],0],[0,0,0,1]]);
const quat=q=>new THREE.Quaternion(q[1],q[2],q[3],q[0]).normalize();
async function asset(name,binary=false){if(!/^[a-z0-9_.-]+$/i.test(name))throw Error('非法外观资源');const r=await fetch('/assets/'+name);if(!r.ok)throw Error('UE 外观资源加载失败');return binary?r.arrayBuffer():r.json()}

// Authored-bind FK: identical hierarchy/calibration to OmegaPlayground Soma23Palette.
// Motion arrays stay untouched; skin sole alignment is display-only.
export function skinPalette(spec,positions,quaternions){
 const bind=spec.bind.map(matrix),inverse=bind.map(m=>m.clone().invert());
 const rotations=quaternions.map(q=>new THREE.Matrix4().makeRotationFromQuaternion(quat(q)));
 const adjusted=rotations.map((m,i)=>m.clone().multiply(rotation(spec.adjust[i])));
 const targets=bind.map(()=>new THREE.Matrix4());
 for(let i=0;i<bind.length;i++){
  const parent=spec.parents[i];
  if(parent>=0)targets[i].copy(targets[parent]).multiply(inverse[parent]).multiply(bind[i]);
  else{
   targets[i].copy(adjusted[spec.hips]).multiply(bind[i]);
   const offset=new THREE.Vector3().setFromMatrixPosition(bind[i]).sub(new THREE.Vector3().setFromMatrixPosition(bind[spec.root])).add(new THREE.Vector3(...spec.root_offset));
   offset.applyMatrix4(adjusted[spec.hips]).add(new THREE.Vector3(...positions[spec.hips]));targets[i].setPosition(offset);
  }
  if(spec.owners[i]>=0){const p=new THREE.Vector3().setFromMatrixPosition(targets[i]);targets[i].copy(adjusted[spec.owners[i]]).multiply(rotation(spec.calibration[i])).setPosition(p)}
 }
 const palettes=targets.map((m,i)=>m.clone().multiply(inverse[i]));
 let physical=Infinity,visual=Infinity;
 spec.sole.corners.forEach((p,i)=>{const b=spec.sole.owners[i];physical=Math.min(physical,new THREE.Vector3(...p).applyMatrix4(rotations[b]).z+positions[b][2])});
 spec.sole.weighted_points.forEach((points,i)=>{let z=0;points.forEach((p,k)=>{const e=palettes[spec.sole.joints[i][k]].elements;z+=e[2]*p[0]+e[6]*p[1]+e[10]*p[2]+e[14]*p[3]});visual=Math.min(visual,z)});
 targets.forEach(m=>m.elements[14]+=physical-visual);
 return {targets,inverse};
}

export async function createSkin(motion,name){
 const spec=await asset(name);
 if(motion.robot!=='sih2300'||spec.robot!==motion.robot||spec.xml_sha256!==motion.xml_sha256)throw Error('UE 外观与 SIH2300 XML 不匹配');
 if(!motion.body_positions||!motion.body_quaternions||motion.body_positions.some(p=>p.length!==spec.body_count)||motion.body_quaternions.some(q=>q.length!==spec.body_count))throw Error('UE 外观缺少完整身体位姿');
 const group=new THREE.Group(),bones=spec.bind.map(()=>new THREE.Bone());
 // Independent world bones: authored hierarchy is evaluated in skinPalette.
 bones.forEach(b=>{b.matrixAutoUpdate=false;group.add(b)});
 const skeleton=new THREE.Skeleton(bones,spec.bind.map(m=>matrix(m).invert()));
 const disposables=[];
 try{await Promise.all(spec.slots.map(async slot=>{
  const attributes={};await Promise.all(Object.entries(slot.attributes).map(async([key,info])=>{const bytes=await asset(info.file,true);const count=info.shape.reduce((a,b)=>a*b,1);if(bytes.byteLength!==count*4)throw Error('UE 网格大小不匹配');attributes[key]=['indices','joints'].includes(key)?new Uint32Array(bytes):new Float32Array(bytes)}));
  const geometry=new THREE.BufferGeometry();disposables.push(geometry);
  for(const [key,item,size]of [['points','position',3],['normals','normal',3],['uv','uv',2]])geometry.setAttribute(item,new THREE.BufferAttribute(attributes[key],size));
  geometry.setIndex(new THREE.BufferAttribute(attributes.indices,1));
  for(let half=0;half<2;half++)for(const [key,item]of [['joints','skinIndex'],['weights','skinWeight']]){
   const array=new Float32Array(attributes[key].length/2);for(let i=0;i<array.length/4;i++)for(let k=0;k<4;k++)array[i*4+k]=attributes[key][i*8+half*4+k];
   geometry.setAttribute(item+(half?'2':''),new THREE.BufferAttribute(array,4));
  }
  const texture=await new THREE.TextureLoader().loadAsync('/assets/'+slot.texture);texture.colorSpace=THREE.SRGBColorSpace;texture.flipY=true;disposables.push(texture);
  const material=new THREE.MeshStandardMaterial({map:texture,roughness:.55,metalness:.2});disposables.push(material);
  // UE5 contains eight influences. Do not truncate/renormalize to Three's default four.
  material.onBeforeCompile=shader=>{
   shader.vertexShader='attribute vec4 skinIndex2;\nattribute vec4 skinWeight2;\n'+shader.vertexShader;
   shader.vertexShader=shader.vertexShader.replace('#include <skinbase_vertex>',THREE.ShaderChunk.skinbase_vertex+'\nmat4 extraSkin = skinWeight2.x * getBoneMatrix(skinIndex2.x) + skinWeight2.y * getBoneMatrix(skinIndex2.y) + skinWeight2.z * getBoneMatrix(skinIndex2.z) + skinWeight2.w * getBoneMatrix(skinIndex2.w);');
   shader.vertexShader=shader.vertexShader.replace('#include <skinning_vertex>',THREE.ShaderChunk.skinning_vertex.replace('transformed =','skinned += extraSkin * skinVertex;\ntransformed ='));
   shader.vertexShader=shader.vertexShader.replace('#include <skinnormal_vertex>',THREE.ShaderChunk.skinnormal_vertex.replace('skinMatrix = bindMatrixInverse','skinMatrix += extraSkin;\nskinMatrix = bindMatrixInverse'));
  };
  const mesh=new THREE.SkinnedMesh(geometry,material);mesh.bind(skeleton,new THREE.Matrix4());mesh.frustumCulled=false;group.add(mesh);
 }));}catch(e){disposables.forEach(d=>d.dispose());skeleton.dispose();throw e}
 return {group,update(i,a){
  const p=motion.body_positions[i].map((v,j)=>v.map((x,k)=>x+(motion.body_positions[i+1][j][k]-x)*a));
  const q=motion.body_quaternions[i].map((v,j)=>{const r=quat(v).slerp(quat(motion.body_quaternions[i+1][j]),a);return[r.w,r.x,r.y,r.z]});
  const {targets}=skinPalette(spec,p,q);bones.forEach((b,j)=>b.matrix.copy(targets[j]));
 },dispose(){disposables.forEach(d=>d.dispose());skeleton.dispose()}};
}
