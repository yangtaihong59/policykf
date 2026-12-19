import numpy as np
import pytest

from policykf_bench.baselines.wolf import wolf_update


@pytest.mark.parametrize("md", [False, True])
def test_wolf_information(md):
    x = np.array([[2.0, 1.0]])
    P = np.array([[[2.0, 0.4], [0.4, 1.0]]])
    H = np.array([[0.1, 1.0], [1.0, -0.2]])
    nu = np.array([[4.0, -3.0]])
    R = np.diag([4.0, 0.25])
    y, C = wolf_update(x, P, nu, H, R, 2.0, md=md)
    prec = np.linalg.inv(R)
    w2 = 1 / (1 + (nu[0] @ (prec if md else np.eye(2)) @ nu[0]) / 4)
    ref = np.linalg.inv(np.linalg.inv(P[0]) + w2 * H.T @ prec @ H)
    np.testing.assert_allclose(C[0], ref)
    np.testing.assert_allclose(y[0], x[0] + ref @ H.T @ prec @ nu[0] * w2)
    with pytest.raises(ValueError):
        wolf_update(x, P, nu, H, R, 0.0)
