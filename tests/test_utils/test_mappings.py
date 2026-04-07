import numpy as np

from few.tests.base import FewTest
from few.utils.mappings.pn import Y_to_x, x_to_Y


class PnMappingsTest(FewTest):
    @classmethod
    def name(cls) -> str:
        return "PN Mappings"

    def test_back_and_forth_scalar_xI(self):
        # When a, p, and e are scalar values
        a = 0.5
        p = 10.0
        e = 0.0
        # Given a x value in the range [-1, 1]
        x_inputs = np.linspace(-1.0, 1.0, 10, endpoint=True)
        self.logger.info(f"{x_inputs=}")
        # Let's map x values to corresponding Y
        Y_inputs = np.array([x_to_Y(a, p, e, x) for x in x_inputs])
        self.logger.info(f"{Y_inputs=}")

        # Then map result Y back to x
        x_outputs = np.array([Y_to_x(a, p, e, Y) for Y in Y_inputs])
        self.logger.info(f"{x_outputs=}")
        # And check that resulting values are close to input ones
        np.testing.assert_allclose(x_outputs, x_inputs, rtol=1e-4)

        # And map once again to Y
        Y_outputs = np.array([x_to_Y(a, p, e, x) for x in x_outputs])
        # And check values match
        np.testing.assert_allclose(Y_outputs, Y_inputs, rtol=1e-4)
