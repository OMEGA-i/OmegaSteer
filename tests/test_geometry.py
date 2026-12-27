import numpy as np
import torch
import mujoco as mj
from omega_steer.representation import make_representation,full_body_motion,features

def test_fixed_visual_bodies_do_not_change_articulated_roundtrip(tmp_path):
    legs=[]
    for side,y in [('left',0.1),('right',-0.1)]:
        legs.append(f'''<body name="{side}_hip" pos="0 {y} -0.1">
          <joint name="{side}_hip_roll_joint" axis="1 0 0"/>
          <body name="{side}_fixed" pos="0 0 -0.2" quat="0.995004 0.0998334 0 0">
            <body name="{side}_ankle" pos="0 0 -0.2">
              <joint name="{side}_ankle_pitch_joint" axis="0 1 0"/>
              <body name="{side}_foot" pos="0.04 0 -0.05">
                <joint name="{side}_ankle_roll_joint" axis="1 0 0"/>
              </body></body></body></body>''')
    xml=tmp_path/'robot.xml'
    xml.write_text('<mujoco><compiler angle="radian"/><default><joint type="hinge"/><geom type="sphere" size="0.02"/></default><worldbody><body name="root"><freejoint/><geom/>'+''.join(legs).replace('<joint name=', '<geom/><joint name=')+'</body></worldbody></mujoco>')
    model=mj.MjModel.from_xml_path(str(xml))
    names=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_JOINT,i) for i in range(1,model.njnt)]
    state=np.zeros((90,13+len(names)));state[:,2]=1;state[:,3]=1
    state[:,0]=np.arange(90)/25*.5
    state[:,13:]=np.sin(np.arange(90)[:,None]/12+np.arange(len(names)))*.15
    rep=make_representation(xml,embodiment='g1')
    assert len(rep.skeleton.body_indices)==7
    pos,rot=full_body_motion(xml,state,names)
    x=features(rep.dual_rep,pos,rot)
    fk=rep.dual_rep.inverse(x,is_normalized=False)['posed_joints']
    ric=rep.dual_rep.inverse(x,is_normalized=False,joint_positions_from='ric_data')['posed_joints']
    error=((fk-fk[:,:1])-(ric-ric[:,:1])).norm(dim=-1)
    assert torch.isfinite(x).all() and error.max()<1e-5
    assert rep.fps==25
    # SONIC target alignment must replace both global displacement and local
    # velocity, while rotating pose geometry to the requested heading.
    from omega_steer.primitive_conditions import align_target
    prompt=x[:5,rep.dual_rep.indices['global_rep']][None]
    goal,local=align_target(rep,rep.dual_rep,prompt,torch.tensor([[[2.,1.,3.]]]),torch.tensor([0.,.3]))
    roots=goal[...,rep.indices['global_root_pos']]
    torch.testing.assert_close(torch.diff(roots[...,[2,0]],dim=1)*25,torch.tensor([[[0.,.3]]]).expand(1,3,2),atol=1e-5,rtol=0)
    torch.testing.assert_close(local[...,rep.dual_rep.local_motion_rep.indices['root']][...,1:3],torch.tensor([[[.3,0.]]]).expand(1,4,2),atol=1e-5,rtol=0)
    torch.testing.assert_close(goal[...,rep.indices['global_root_heading']],torch.tensor([[[1.,0.]]]).expand(1,4,2),atol=1e-5,rtol=0)
