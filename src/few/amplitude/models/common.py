import h5py

from ...utils.baseclasses import ParallelModuleBase

class ModeBuilder(ParallelModuleBase):
    """Class for building mode indices arrays and providing related utilities."""
    def __init__(self, force_backend = None):
        ParallelModuleBase.__init__(self, force_backend=force_backend)

    @classmethod
    def supported_backends(cls):
        return cls.GPU_RECOMMENDED()

    def __call__(self, lmax = 2, kmax = 0, nmax = 0):
        """Builds the box of (l, m, k, n) mode indices for given lmax, kmax, and nmax. 
        The modes are ordered in the same way as the original data files for correct mode sorting."""
        md = []
        for l in range(2, lmax + 1):
            for m in range(0, l + 1):
                for k in range(-kmax, kmax + 1):
                    for n in range(-nmax, nmax + 1):
                        md.append((l, m, k, n))

        md = self.xp.asarray(md)

        # mask for m == 0
        m0mask = self.xp.array(
            [
                m == 0
                for l, m, k, n in md
            ]
        )

        # sorts so that order is m=0, m<0, m>0
        m0sort = self.xp.concatenate(
            [
                self.xp.arange(md.shape[0])[m0mask],
                self.xp.arange(md.shape[0])[~m0mask],
            ]
        )

        # sorts the mode indexes
        md = self.xp.asarray(md).T[:, m0sort].astype(self.xp.int32)
        return md.T
    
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