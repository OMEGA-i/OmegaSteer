"""SONIC-style target alignment; global/local conditions share one root path."""
import torch


def align_target(global_rep, dual_rep, prompt, start_position, command_vxy, horizon=64, fps=25, start_heading=0., yaw_rate=0., velocity_frame="world", anchor_frame=0):
    # Rotate the whole target pose to its commanded heading, not just root fields.
    # Flatten time into batch so heading correction is per-frame as in SONIC.
    b,t,d = prompt.shape
    frames = torch.arange(horizon-4,horizon-4+t,device=prompt.device,dtype=prompt.dtype)
    times = (frames-anchor_frame)/fps
    heading = torch.as_tensor(start_heading,device=prompt.device,dtype=prompt.dtype).reshape(-1,1)
    angles = heading + times[None]*yaw_rate
    aligned = global_rep.change_first_heading(prompt.reshape(b*t,1,d),angles.expand(b,t).reshape(-1),False,False).reshape(b,t,d)
    if velocity_frame == 'heading_local':
        displacement = integrate_heading_velocity(command_vxy, heading, times, yaw_rate)
    elif velocity_frame == 'world':
        displacement = times[None,:,None]*command_vxy
    else:
        raise ValueError('Unknown velocity frame')
    # World XY maps to feature ZX (feature Y is vertical).
    aligned[...,global_rep.indices['global_root_pos_2d']] = start_position[...,[0,2]] + displacement[...,[1,0]]
    local = dual_rep.global_to_local(aligned,False,False,lengths=torch.full((b,),t,device=prompt.device,dtype=torch.long))
    return aligned[:,:4],local[:,:4]


def integrate_heading_velocity(command_vxy, heading, times, yaw_rate):
    """Integrate constant body-frame velocity and yaw rate into world XY offsets.

    Heading 0 faces world +X, positive yaw turns toward world +Y (left).
    sinc formulation is continuous at zero yaw rate.
    """
    half_turn = times[None] * yaw_rate / 2
    middle = heading + half_turn
    length = times[None] * torch.sinc(half_turn / torch.pi)
    vx, vy = command_vxy.unbind(-1)
    return torch.stack((length*(torch.cos(middle)*vx-torch.sin(middle)*vy),
                        length*(torch.sin(middle)*vx+torch.cos(middle)*vy)), -1)
