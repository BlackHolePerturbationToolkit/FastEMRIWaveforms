from few.tests.base import FewTest
from few.utils.inputs import populate_dict_with_mass_parameters

test_dict = {
    "m1": 1e6,
    "m2": 10.0,
}

test_dict["q"] = test_dict["m1"] / test_dict["m2"]
test_dict["epsilon"] = 1 / test_dict["q"]
test_dict["M"] = test_dict["m1"] + test_dict["m2"]
test_dict["mu"] = (test_dict["m1"] * test_dict["m2"]) / test_dict["M"]
test_dict["nu"] = test_dict["mu"] / test_dict["M"]
test_dict["Mc"] = (test_dict["nu"] ** (3.0 / 5.0)) * test_dict["M"]


class UtilityTest(FewTest):
    @classmethod
    def name(self) -> str:
        return "Inputs"

    def test_populate_dict_with_mass_parameters(self):
        test_cases = [
            ["m1", "m2"],
            ["m1", "epsilon"],
            ["m2", "q"],
            ["M", "mu"],
            ["M", "q"],
            ["Mc", "q"],
            ["Mc", "M"],
            ["mu", "Mc"],
        ]

        for keys in test_cases:
            with self.subTest(keys=keys):
                input_dict = {key: test_dict[key] for key in keys}
                populate_dict_with_mass_parameters(input_dict)
                for key in test_dict.keys():
                    self.assertAlmostEqual(input_dict[key], test_dict[key], places=7)
