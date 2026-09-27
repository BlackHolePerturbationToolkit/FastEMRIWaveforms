"""Benchmark the frequency-domain stationary-phase mode sum (`LMKNInterpolatedFDModeSum`).

Times the summation alone (trajectory and amplitudes are built once, outside the timings), on
the GPU backend and optionally the CPU backend, and checks GPU/CPU parity. Also reports the
problem shape (modes, knot segments, frequency bins, bins swept per mode and segment), which
decides between the kernel layouts discussed for GPU optimisation.

Usage (on a CUDA machine, in an environment with the FEW CUDA backend installed):

    python dev_tests/bench_fd_summation.py --duration 3.15e7 --dt 10 --repeats 5

For Nsight Compute, profile a single call:

    ncu --target-processes all -k regex:make_waveform_fd -c 1 \\
        python dev_tests/bench_fd_summation.py --repeats 1 --no-cpu
"""

import argparse
import time

import numpy as np


def _build(force_backend, params, duration):
    from few.waveform.models import GSFEccentricWaveform

    return GSFEccentricWaveform(force_backend=force_backend)(
        dict(params),
        output_domain="fd",
        output_frame="source",
        trajectory_kwargs=dict(duration=duration),
    )


def _sync(xp):
    if hasattr(xp, "cuda"):
        xp.cuda.Device().synchronize()


def _time(fn, xp, repeats):
    fn()  # warm-up (allocations, first-call overheads)
    _sync(xp)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        _sync(xp)
        times.append(time.perf_counter() - t0)
    return np.median(times), np.min(times)


def _to_host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--m1", type=float, default=1e6)
    parser.add_argument("--m2", type=float, default=10.0)
    parser.add_argument("--chi1", type=float, default=0.5)
    parser.add_argument("--p", type=float, default=10.0)
    parser.add_argument("--e", type=float, default=0.3)
    parser.add_argument("--duration", type=float, default=3.15e7, help="seconds")
    parser.add_argument("--dt", type=float, default=10.0, help="seconds")
    parser.add_argument("--polish-steps", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-cpu", action="store_true", help="skip the CPU timing and parity check")
    parser.add_argument("--backend", default="gpu", help="backend to benchmark (default: gpu)")
    args = parser.parse_args()

    params = dict(
        m1=args.m1, m2=args.m2, chi1=args.chi1, p=args.p, e=args.e, x=1.0,
        distance=1.0, theta=0.7, phi=-np.pi / 2,
    )
    call = dict(dt=args.dt, polish_steps=args.polish_steps)

    gen = _build(args.backend, params, args.duration)
    fd = gen.instantiated_summation_module
    xp = fd.xp
    print(f"backend: {fd.backend.name}  ({type(fd).__name__})")

    out = fd(apply_harmonics=True, **call)
    f = fd.frequencies
    n_modes = fd.mode_result.modes_arr.shape[0]
    n_seg = len(fd.t_knots) - 1
    start, end = fd.bin_ranges(f, 1.0)
    counts = _to_host(xp.maximum(end - start + 1, 0))
    nonzero = counts[counts > 0]
    print(
        f"modes {n_modes}, knot segments {n_seg}, frequency bins {f.size}, "
        f"(mode, segment) pairs with bins {nonzero.size}/{counts.size}"
    )
    print(
        f"bins per (mode, segment): total {int(counts.sum())}, "
        f"median {np.median(nonzero):.0f}, p90 {np.percentile(nonzero, 90):.0f}, max {nonzero.max()}"
    )

    timings = {
        "bin ranges (pass A)": lambda: fd.bin_ranges(f, 1.0),
        "full call, ungrouped": lambda: fd(apply_harmonics=True, **call),
        "full call, group_modes_by='mode'": lambda: fd(group_modes_by="mode", **call),
    }
    for name, fn in timings.items():
        med, best = _time(fn, xp, args.repeats)
        print(f"{args.backend:>4s} {name:34s} median {med * 1e3:9.2f} ms   best {best * 1e3:9.2f} ms")

    if args.no_cpu or args.backend == "cpu":
        return

    gen_cpu = _build("cpu", params, args.duration)
    fd_cpu = gen_cpu.instantiated_summation_module
    out_cpu = fd_cpu(apply_harmonics=True, **call)
    med, best = _time(lambda: fd_cpu(apply_harmonics=True, **call), np, max(1, args.repeats // 2))
    print(f" cpu {'full call, ungrouped':34s} median {med * 1e3:9.2f} ms   best {best * 1e3:9.2f} ms")

    host = _to_host(out)
    scale = np.abs(out_cpu).max()
    err = np.abs(host - out_cpu).max() / scale
    print(f"GPU vs CPU max |diff| / max |CPU| = {err:.2e}")


if __name__ == "__main__":
    main()
