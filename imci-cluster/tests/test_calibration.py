import json
from types import SimpleNamespace

import numpy as np
import pytest
from imci.cluster import _calibration as cal, _cuda
from imci.cluster.calibrate import _same_partition, calibrate


def row(n, d, cpu, fused, matrix, batch=None):
    return {"n":n,"d":d,"timings":{
        "rust":{"seconds":cpu,"batch":None},
        "fused":{"seconds":fused,"batch":n if batch is None else batch},
        "matrix":{"seconds":matrix,"batch":n if batch is None else batch}}}


@pytest.mark.parametrize('gpu_time,expected',[(.1,'matrix'),(2.,'rust')])
def test_device_relative_performance(monkeypatch,tmp_path,gpu_time,expected):
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path))
    cp=object()
    monkeypatch.setattr(_cuda,'cuda_module',lambda required:cp)
    monkeypatch.setattr(_cuda,'effective_batch',lambda cp,b,n,d,backend:n)
    monkeypatch.setattr(cal,'load_profile',lambda *args:[row(2048,16,1.,2*gpu_time,gpu_time)])
    assert _cuda.choose_backend('auto','auto',2048,16)[0]==expected
    assert _cuda.choose_backend('cuda','auto',2048,16)==('matrix',cp)


def test_uncalibrated_cuda_override(monkeypatch,tmp_path):
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path))
    cp=object()
    monkeypatch.setattr(_cuda,'cuda_module',lambda required:cp)
    monkeypatch.setattr(cal,'load_profile',lambda *args:None)
    monkeypatch.setattr(_cuda,'effective_batch',lambda cp,b,n,d,backend:n)
    for backend in ('auto','matrix','fused'):
        with pytest.warns(RuntimeWarning,match='python -m imci.cluster.calibrate'):
            assert _cuda.choose_backend('cuda',backend,100,2)==('matrix' if backend=='auto' else backend,cp)
    with pytest.warns(RuntimeWarning,match='calibration'):
        assert _cuda.choose_backend('auto','auto',100,2)==('rust',None)


def test_memory_can_reverse_choice(monkeypatch,tmp_path):
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path))
    cp=object()
    monkeypatch.setattr(_cuda,'cuda_module',lambda required:cp)
    monkeypatch.setattr(cal,'load_profile',lambda *args:[row(2048,16,1.,.5,.1)])
    monkeypatch.setattr(_cuda,'effective_batch',lambda cp,b,n,d,backend:1 if backend=='matrix' else n)
    assert _cuda.choose_backend('auto','auto',2048,16)==('fused',cp)
    def oom(*args): raise MemoryError('no scratch')
    monkeypatch.setattr(_cuda,'effective_batch',oom)
    with pytest.warns(RuntimeWarning,match='No applicable CUDA'):
        assert _cuda.choose_backend('auto','auto',2048,16)==('rust',None)


def test_profile_matching_and_corruption(monkeypatch,tmp_path):
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path))
    monkeypatch.setattr(cal,'fingerprint',lambda cp,w,b:{'gpu':cp,'workers':w,'batch':b})
    rows=[row(128,2,1.,.5,.1)]
    identity=cal.fingerprint('gpu-a',4,128)
    path=cal.save_profile(identity,rows)
    assert cal.load_profile('gpu-a',4,128)==rows
    assert cal.load_profile('gpu-b',4,128) is None
    assert cal.load_profile('gpu-a',8,128) is None
    assert cal.load_profile('gpu-a',4,256) is None
    path.write_text('{broken json')
    assert cal.load_profile('gpu-a',4,128) is None


def test_interpolation_and_ineligible_corners():
    rows=[row(100,2,1.,.1,.4),row(400,2,4.,1.6,.4)]
    scores,outside=cal.estimate(rows,200,2,{'fused':200,'matrix':200},4096,('rust','fused','matrix'))
    assert not outside
    assert np.exp(scores['fused'])==pytest.approx(.2)
    assert np.exp(scores['matrix'])==pytest.approx(.2)
    del rows[1]['timings']['matrix']
    scores,outside=cal.estimate(rows,200,2,{'fused':200,'matrix':200},4096,('rust','fused','matrix'))
    assert 'matrix' not in scores
    _,outside=cal.estimate(rows,800,2,{'fused':800},4096,('rust','fused'))
    assert outside


def test_profile_never_benchmarks_on_fit(monkeypatch,tmp_path):
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path / 'missing'))
    from imci.cluster import QuantumClustering
    with pytest.warns(RuntimeWarning,match='calibration'):
        model=QuantumClustering(.5,device='auto').fit([[0.],[0.]])
    assert model.backend_=='rust'
    assert not (tmp_path/'missing').exists()


def test_partition_equivalence():
    assert _same_partition(np.array([0,0,1,-1]),np.array([2,2,5,-1]))
    assert not _same_partition(np.array([0,0,1,-1]),np.array([2,3,5,-1]))
    assert not _same_partition(np.array([0,0,1,-1]),np.array([2,2,-1,5]))


def test_invalid_calibration_parameters():
    for kwargs in ({'sizes':[]},{'dimensions':[0]},{'repeats':0},{'workers':-1},{'batch_size':0}):
        with pytest.raises(ValueError):
            calibrate(**kwargs)


def test_manual_calibration_profile(monkeypatch,tmp_path):
    import importlib
    mod=importlib.import_module('imci.cluster.calibrate')
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path))
    cp=SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(deviceSynchronize=lambda:None)))
    monkeypatch.setattr(mod,'cuda_module',lambda required:cp)
    monkeypatch.setattr(cal,'fingerprint',lambda cp,w,b:{'workers':w,'batch':b})
    calls=[]
    def fit(cp,backend,x,sigma,batch,native,config):
        calls.append(backend)
        if backend=='fused':
            raise RuntimeError('unsupported test device')
        return native.fit(*config),min(batch,len(x))
    monkeypatch.setattr(mod,'fit_cuda',fit)
    path=calibrate(sizes=[16],dimensions=[2],workers=1,batch_size=8,repeats=1)
    data=json.loads(path.read_text())
    assert set(data['rows'][0]['timings'])=={'rust','matrix'}
    assert 'fused' in data['rows'][0]['errors']
    assert calls==['fused','matrix','matrix']
    assert cal.load_profile(cp,1,8)==data['rows']


def test_failed_calibration_does_not_save_profile(monkeypatch,tmp_path):
    import importlib
    mod=importlib.import_module('imci.cluster.calibrate')
    monkeypatch.setenv('IMCI_CLUSTER_CALIBRATION_DIR',str(tmp_path))
    monkeypatch.setattr(mod,'cuda_module',lambda required:object())
    monkeypatch.setattr(cal,'fingerprint',lambda cp,w,b:{'workers':w,'batch':b})
    def fail(*args): raise RuntimeError('unsupported test device')
    monkeypatch.setattr(mod,'fit_cuda',fail)
    with pytest.raises(RuntimeError,match='no CUDA calibration case passed'):
        calibrate(sizes=[16],dimensions=[2],workers=1,batch_size=8,repeats=1)
    assert not list(tmp_path.iterdir())
