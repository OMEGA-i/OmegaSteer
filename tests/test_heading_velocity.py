import math
import torch
from omega_steer.primitive_conditions import integrate_heading_velocity


def path(v, heading, w=0.):
    return integrate_heading_velocity(torch.tensor(v),torch.tensor([[heading]]),torch.tensor([1.]),w)[0,0]


def test_heading_local_axes():
    torch.testing.assert_close(path([1.,0.],0),torch.tensor([1.,0.]))
    torch.testing.assert_close(path([1.,0.],math.pi/2),torch.tensor([0.,1.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(path([0.,1.],math.pi/2),torch.tensor([-1.,0.]),atol=1e-6,rtol=0)
    torch.testing.assert_close(path([1.,0.],math.pi),torch.tensor([-1.,0.]),atol=1e-6,rtol=0)


def test_turning_arc_and_zero_limit():
    torch.testing.assert_close(path([1.,0.],0,math.pi/2),torch.tensor([2/math.pi,2/math.pi]))
    torch.testing.assert_close(path([1.,0.],0,1e-8),path([1.,0.],0),atol=1e-7,rtol=0)
    torch.testing.assert_close(path([0.,0.],1.,.6),torch.zeros(2))
