// Canonical SIH assets need no per-robot yaw correction. Reject legacy previews.
export function displayFrame(motion){
 if(motion.robot==='sih2300' && (
  motion.xml_sha256!=='db4ca941415e45af61058a288cf25c4598066f0f91b65a174518dfb7883eff96' ||
  motion.root_coordinate_frame!=='x-forward-y-left-z-up-v1' ||
  motion.world_frame!=='bones-mujoco-zup-rx90-v2'))
  throw Error('旧 SIH2300 预览已隔离，请等待新版坐标契约数据');
 return motion;
}
