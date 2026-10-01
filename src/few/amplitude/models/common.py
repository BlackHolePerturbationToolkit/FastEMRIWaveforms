import h5py


def load_region_amplitude_data(
        file_path: str,
        region_ref: str,
    ):
    region_name = "region" + region_ref
    coeffs_name = "CoeffsRegion" + region_ref

    with h5py.File(file_path, "r") as f:
            region = f[region_name]
            coeffs = region[coeffs_name][()]

            w_knots = region["w_knots"][()]
            u_knots = region["u_knots"][()]
            z_knots = region["z_knots"][()]

    return w_knots, u_knots, z_knots, coeffs