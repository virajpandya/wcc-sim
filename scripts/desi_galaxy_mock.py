"""Mock WCC frame of the galaxies in the DESI Legacy Surveys Tractor catalog.

Run:  python scripts/desi_galaxy_mock.py [--ra 150.12 --dec 2.2] [--quick] [--plot]
(network needed on first run for the Tractor and Gaia queries; both are cached)

Queries the Tractor catalog for one WCC frame, turns every resolved source
into a SersicComponent (wcc_sim.deepfields.desi.tractor_to_sersic, which
documents the mapping and its limits), and simulates the frame with the real
Gaia stars underneath. With --plot it also fetches the Legacy Surveys cutout
and shows both in greyscale on one coarse grid.

Writes the frame (mock_wcc.fits), the components (tractor_components.ecsv)
and the figure to --out-dir.
"""

import argparse
import os
import time
import warnings

import numpy as np

from wcc_sim import detector_frame, empty_catalog, simulate_field
from wcc_sim.deepfields import desi
from wcc_sim.deepfields.images import bin_image, bin_wcs, grey, regrid

COSMOS = (150.12, 2.20)


def plot_comparison(field, n_comps, ra, dec, band, path, bin_factor=16):
    """Legacy Surveys cutout beside the mock frame, both on one coarse pixel grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    binned = bin_image(field.image_e, bin_factor)          # what WCC records, noise included
    coarse_wcs = bin_wcs(field.wcs, bin_factor)
    size = 1.1 * max(field.image_e.shape) * field.params.get("plate_scale_mas", 16.87) / 1000.0
    ls, ls_wcs = desi.fetch_cutout(ra, dec, size, band=band)
    ls_on_grid = regrid(ls, ls_wcs, coarse_wcs, binned.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, img, title in ((axes[0], ls_on_grid, f"Legacy Surveys DR10 {band}"),
                           (axes[1], binned, f"mock WCC ({n_comps} Sersic galaxies + Gaia)")):
        ax.imshow(grey(img), origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.set(title=title, xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ra", type=float, default=COSMOS[0])
    ap.add_argument("--dec", type=float, default=COSMOS[1])
    ap.add_argument("--sensorfilter", default="zwo:r")
    ap.add_argument("--release", default="ls_dr10", help="Data Lab schema, e.g. ls_dr9")
    ap.add_argument("--exptime", type=float, default=300.0)
    ap.add_argument("--pa", type=float, default=0.0, help="detector rotation, deg E of N")
    ap.add_argument("--max-mag", type=float, default=None,
                    help="drop galaxies fainter than this AB mag in the WCC band")
    ap.add_argument("--quick", action="store_true", help="1024x1024 subarray")
    ap.add_argument("--no-gaia", action="store_true", help="galaxies only")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache-dir", default=None, help="default: ~/.cache/wcc_sim/deepfields")
    ap.add_argument("--out-dir", default="desi_mock_out")
    ap.add_argument("--plot", action="store_true", help="also fetch the Legacy Surveys cutout and compare")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    shape = (1024, 1024) if args.quick else None
    frame = detector_frame(args.sensorfilter, (args.ra, args.dec), pa=args.pa, shape=shape)
    ny, nx = frame.shape
    half_diag = 0.5 * np.hypot(nx, ny) * frame.plate_scale_mas / 1000.0

    t0 = time.time()
    tractor = desi.fetch_tractor(args.ra, args.dec, half_diag + desi.QUERY_MARGIN_ARCSEC,
                                 release=args.release, cache_dir=args.cache_dir)
    comps, truth = desi.tractor_to_sersic(tractor, frame, args.sensorfilter, max_mag=args.max_mag)
    kinds, counts = np.unique(np.asarray(tractor["type"]).astype(str), return_counts=True)
    print(f"Tractor rows {len(tractor)} ({', '.join(f'{k} {c}' for k, c in zip(kinds, counts))}) "
          f"-> {len(comps)} Sersic components ({time.time() - t0:.1f} s)")
    if not comps:
        raise SystemExit("no resolved Tractor sources in this field (outside the footprint?)")
    truth.write(os.path.join(args.out_dir, "tractor_components.ecsv"), format="ascii.ecsv", overwrite=True)

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        field = simulate_field(args.ra, args.dec, sensorfilter=args.sensorfilter, exptime=args.exptime,
                               pa=args.pa, shape=shape, seed=args.seed, extended_sources=comps,
                               catalog=empty_catalog() if args.no_gaia else None,
                               cache_dir=os.path.join(args.out_dir, "gaia_cache"))
    print(f"simulated {nx}x{ny} px in {time.time() - t0:.1f} s; {len(field.catalog)} Gaia stars")
    field.write(os.path.join(args.out_dir, "mock_wcc.fits"))
    if args.plot:
        band = args.sensorfilter.split(":")[1]
        band = band if band in ("g", "r", "z") else "r"
        plot_comparison(field, len(comps), args.ra, args.dec, band,
                        os.path.join(args.out_dir, "mock_vs_legacysurvey.png"))
    print(f"wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
