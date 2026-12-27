import pytest
import omega_steer.streaming as streaming

class FakeResident:
    def __init__(self, robot, *args): self.robot=robot
    def session(self): return dict(sequence=0,last=streaming.time.monotonic())
    def step(self, session, vx, vy, wz=0.):
        session['sequence']+=1
        return dict(sequence=session['sequence'])

def test_session_order_and_exclusion(monkeypatch):
    monkeypatch.setattr(streaming,'Resident',FakeResident)
    m=streaming.StreamManager(None,None)
    result=m.request('g1',None,0,0,0)
    token=result['session']
    other=m.request('g1',None,0,0,0)
    assert other['session']!=token
    assert m.request('h2',None,0,0,0)['sequence']==1
    with pytest.raises(ValueError,match='Out-of-order'): m.request('g1',token,0,0,0)
    with pytest.raises(ValueError,match='expired'): m.request('h2',token,1,0,0)
    assert m.request('g1',token,1,0,0)['sequence']==2
    m.sessions[token]['last']-=121
    with pytest.raises(ValueError,match='expired'): m.request('g1',token,2,0,0)
    assert m.request('g1',None,0,0,0)['sequence']==1
