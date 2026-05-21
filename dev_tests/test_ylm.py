import numpy as np

from few.amplitude.ylm import GetYlms


def test_ylms():
    ylm = GetYlms()

    # int inputs
    np.testing.assert_allclose(
        ylm(2, 2, 1.0, 0.3),
        0.30878955111651396 + 0.2112542979501157j,
    )
    np.testing.assert_allclose(
        ylm(4, -3, 2.0, 0.1),
        0.11564282752815112 - 0.03577251856181077j,
    )

    # array inputs for l, m
    ylms = ylm(np.array([5, 4]), np.array([2, -1]), 1.0, 0.3)
    np.testing.assert_allclose(
        ylms,
        np.array(
            [
                -0.12267424266796564 - 0.08392596484459626j,
                0.37975916907591606 - 0.11747327711681067j,
            ]
        ),
    )
