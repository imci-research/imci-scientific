import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from imci.cluster.bandwidth import BandwidthPartition, analyze_bandwidths, _ari


def part(sigma, labels):
    return BandwidthPartition(sigma, np.asarray(labels))


def test_permutations_and_maximal_intervals():
    labels = [0]*4+[1]*4
    r = analyze_bandwidths([part(4, labels), part(1, labels), part(2, [9]*4+[7]*4), part(8, [0]*8)])
    assert len(r.stable_intervals) == 1
    p = r.stable_intervals[0]
    assert (p.start, p.end, p.samples, p.n_clusters, p.min_ari) == (1, 4, 3, 2, 1)
    assert p.log_span == pytest.approx(np.log(4))
    assert r.transitions[0].ari == 1


def test_unresolved_breaks_stability():
    a = [0]*4+[1]*4
    r = analyze_bandwidths([part(1,a),part(2,[-1]+a[1:]),part(4,a)])
    assert not r.stable_intervals
    assert r.partitions[1].coverage == .875
    assert any(link.target == -1 for link in r.transitions[0].links)


def test_membership_conservation():
    a, b = part(1,[0,0,1,1,-1]), part(2,[2,3,2,2,3])
    links = analyze_bandwidths([a,b]).transitions[0].links
    assert sum(link.count for link in links) == 5
    for label in np.unique(a.labels):
        assert sum(link.source_fraction for link in links if link.source == label) == pytest.approx(1)
    for label in np.unique(b.labels):
        assert sum(link.target_fraction for link in links if link.target == label) == pytest.approx(1)
    assert all(0 < link.jaccard <= 1 for link in links)


def test_no_chained_drift():
    labels = [0]*20+[1]*20
    scales = [part(1, labels)]
    for i in range(3):
        labels = labels.copy()
        labels[19-i] = 1
        scales.append(part(i+2, labels))
    r = analyze_bandwidths(scales, ari_threshold=.85)
    assert not any(t.start == 1 and t.end == 4 for t in r.stable_intervals)


@pytest.mark.parametrize('n', [1,2,8,100,10000])
def test_ari_against_sklearn(n):
    rng = np.random.default_rng(n)
    for _ in range(10):
        a, b = rng.integers(-1,5,size=(2,n))
        assert _ari(part(1,a),part(2,b)) == pytest.approx(adjusted_rand_score(a,b), abs=1e-14)


def test_single_observation():
    r = analyze_bandwidths([part(1,[0]), part(2,[0])])
    assert not r.stable_intervals and r.transitions[0].ari == 1


def test_inputs_and_immutability():
    source = np.array([0,1])
    a = part(1,source)
    source[0] = 9
    assert a.labels.tolist() == [0,1]
    with pytest.raises(ValueError): a.labels[0] = 3
    with pytest.raises(ValueError): part(0,[0,1])
    with pytest.raises(ValueError): part(1,[-2,1])
    with pytest.raises(ValueError): part(1,[0.5,1.])
    with pytest.raises(ValueError): part(1,np.array([2**63],dtype=np.uint64))
    with pytest.raises(ValueError): analyze_bandwidths([a,a])
    with pytest.raises(ValueError): analyze_bandwidths([a,part(2,[1])])
    with pytest.raises(ValueError): analyze_bandwidths([a],ari_threshold=-1)


def test_scan_native():
    from imci.cluster import scan_bandwidths, QuantumClustering
    x = np.array([[-2.1],[-2.],[-1.9],[1.9],[2.],[2.1]])
    r = scan_bandwidths(x,[.75,.4,.5],workers=1)
    assert [p.sigma for p in r.partitions] == [.4,.5,.75]
    for p in r.partitions:
        q = QuantumClustering(p.sigma,workers=1).fit(x)
        np.testing.assert_array_equal(p.labels,q.labels_)
        assert p.backend == 'rust'
    with pytest.raises(ValueError): scan_bandwidths(x,[1.,1.])
