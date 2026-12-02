import numpy as np
import pytest

from imci.cluster import (BandwidthPartition, QuantumClustering, QuantumPotential,
                          analyze_bandwidths)


@pytest.mark.parametrize("data", [np.array([[1 + 2j]]), [[1 + 0j]],
                                 np.array([[1 + 2j]], dtype=object),
                                 np.array([[np.complex128(1 + 2j)]], dtype=object)])
def test_complex_coordinates(data):
    with pytest.raises(ValueError, match="real"):
        QuantumPotential(data, 1.)
    with pytest.raises(ValueError, match="real"):
        QuantumClustering(1.).fit(data)


def test_complex_query_coordinates():
    model = QuantumClustering(1.).fit([[0.]])
    for query in (model.predict, model.potential, model.gradient):
        with pytest.raises(ValueError, match="real"):
            query(np.array([[0. + 1j]]))


def test_complex_bandwidth():
    with pytest.raises(ValueError, match="real"):
        QuantumPotential([[0.]], np.complex128(1 + 0j))
    with pytest.raises(ValueError, match="real"):
        BandwidthPartition(np.complex128(1 + 0j), np.array([0]))
    with pytest.raises(ValueError, match="real"):
        analyze_bandwidths([BandwidthPartition(1., np.array([0]))],
                           ari_threshold=np.complex128(0.9 + 0j))


def test_transitive_training_group_and_prediction():
    # Four distinct minima, joined transitively by an intentionally large
    # grouping tolerance. No single representative is near all endpoints.
    x = np.arange(4, dtype=float).reshape(-1, 1)
    model = QuantumClustering(0.1, merge_tol=11., workers=1).fit(x)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0])
    assert len(model.cluster_centers_) == 1
    pred = model.predict(x, return_diagnostics=True)
    assert np.any(pred.labels == -1)
    assert np.all(pred.statuses[pred.labels == -1] == "unknown_minimum")
