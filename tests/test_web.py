from omega_steer.web_server import safe_file, status, handler
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen
from urllib.error import HTTPError
import json


def test_read_only_status_and_paths(tmp_path):
    stage = tmp_path/'g1/fsq100k_25fps/tokenizer'
    stage.mkdir(parents=True)
    (stage/'audit.json').write_text('{}')
    (stage/'swanlab_sync.json').write_text(json.dumps({'last_step':123,'run_id':'private','url':'https://swanlab.cn/x'}))
    view = status(tmp_path)
    assert view['robots'][0]['stages']['tokenizer']['step'] == 123
    assert not view['robots'][0]['generation_ready']
    assert 'private' not in json.dumps(view)
    assert safe_file(stage, '../tokenizer/audit.json') == stage/'audit.json'
    assert safe_file(stage, '../../../outside') is None
    (stage/'escape').symlink_to('/etc/passwd')
    assert safe_file(stage, 'escape') is None


def test_http_allowlist(tmp_path):
    web=tmp_path/'web'; assets=tmp_path/'assets'
    web.mkdir(); assets.mkdir()
    (web/'index.html').write_text('OmegaSteer')
    (assets/'library.json').write_text('{"motions":[{"file":"motion.json"}]}')
    (assets/'motion.json').write_text('{"fps":25}')
    (assets/'secret.key').write_text('not public')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(web,assets,tmp_path/'runs'))
    worker=Thread(target=server.serve_forever,daemon=True);worker.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        assert urlopen(base+'/').read()==b'OmegaSteer'
        assert json.load(urlopen(base+'/motions/motion.json'))['fps']==25
        for path in ['/motions/secret.key','/../assets/secret.key','/api/stop']:
            try:
                urlopen(base+path)
                assert False, path
            except HTTPError as e:
                assert e.code==404
    finally:
        server.shutdown();server.server_close();worker.join()


def test_compiled_appearance_mesh_and_primitives(tmp_path):
    import mujoco as mj
    import numpy as np
    from omega_steer.web_appearance import export_appearance
    model=mj.MjModel.from_xml_string('''<mujoco><asset><mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 2 1  0 1 3  0 3 2  1 2 3"/></asset><worldbody><body><freejoint/><geom type="mesh" mesh="tetra" contype="0" conaffinity="0" pos="1 2 3"/><geom type="sphere" size="0.1"/></body></worldbody></mujoco>''')
    name,files=export_appearance(model,'g1','hash',tmp_path)
    result=json.loads((tmp_path/name).read_text())
    assert len(result['geoms'])==1  # No duplicate collision envelope
    g=result['geoms'][0]
    assert np.allclose(g['position'],model.geom_pos[0])
    assert np.allclose(g['quaternion'],model.geom_quat[0])
    m=result['meshes'][g['mesh']]
    vertices=np.frombuffer((tmp_path/m['file']).read_bytes(),dtype='<f4',count=m['vertices']*3).reshape(-1,3)
    assert np.array_equal(vertices,model.mesh_vert)
    assert all((tmp_path/f).exists() for f in files)
    simple=mj.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom type="capsule" size=".1 .3"/></body></worldbody></mujoco>')
    name,_=export_appearance(simple,'sih2300','hash',tmp_path)
    assert not json.loads((tmp_path/name).read_text())['visual_layer']


def test_authentication_covers_every_resource(tmp_path):
    import base64
    from urllib.request import Request
    web=tmp_path/'web'; assets=tmp_path/'assets'
    web.mkdir();assets.mkdir()
    (web/'index.html').write_text('protected')
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(web,assets,tmp_path/'runs',{'username':'tester','password':'secret'}))
    worker=Thread(target=server.serve_forever,daemon=True);worker.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        for path in ['/', '/api/status', '/api/library', '/assets/model.bin', '/motions/clip.json', '/app.js']:
            for auth in ['', 'Basic !!!', 'Basic '+base64.b64encode(b'tester:wrong').decode()]:
                try:
                    urlopen(Request(base+path,headers={'Authorization':auth}))
                    assert False
                except HTTPError as e:
                    assert e.code==401
                    assert 'Basic realm=' in e.headers['WWW-Authenticate']
        auth='Basic '+base64.b64encode(b'tester:secret').decode()
        response=urlopen(Request(base+'/',headers={'Authorization':auth}))
        assert response.read()==b'protected'
        assert response.headers['Cache-Control']=='private, no-store'
        assert json.load(urlopen(Request(base+'/api/status',headers={'Authorization':auth})))['output_fps']==25
    finally:
        server.shutdown();server.server_close();worker.join()
