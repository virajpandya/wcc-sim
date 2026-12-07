"""Ground-based DESI imaging (the DESI Legacy Imaging Surveys) for WCC deep fields: cutouts, the Tractor
catalog, Tractor galaxies as Sersic components, and (secondary) DESI spectra.

    from wcc_sim.deepfields import desi
    data, wcs = desi.fetch_cutout(189.19, 62.20, 60.0, band="r")      # nanomaggies per 0.262" pixel
    tractor = desi.fetch_tractor(189.19, 62.20, 40.0)                  # every source within 40" (box)
    comps, truth = desi.tractor_to_sersic(tractor, frame, "zwo:r")     # SersicComponents for simulate_field

The imaging is the DESI Legacy Imaging Surveys (DR10 by default; g, r, z from
BASS and MzLS in the north, DECaLS/DECam in the south, about 1" seeing), the
survey that selected DESI's targets. Cutouts come from the legacysurvey.org
viewer, the Tractor catalog from NOIRLab Astro Data Lab (falling back to the
viewer). The spectra (:func:`galaxy_spectra`, :func:`spectrum`) are DESI DR1
fibre spectra from NOIRLab SPARCL and need ``pip install sparclclient``.
Everything is cached (:func:`wcc_sim.deepfields.cache_dir`).

Tractor columns -> :class:`wcc_sim.SersicComponent` (:func:`tractor_to_sersic`):

    type EXP / REX -> n = 1,  DEV -> n = 4,  SER -> n = ``sersic``
    shape_r        -> r_eff_arcsec (half-light radius)
    shape_e1/e2    -> ellip = 1 - q with q = (1 - e) / (1 + e), e = |(e1, e2)|;
                      position angle (E of N) = 0.5 * atan2(e2, e1), checked against
                      LS-DR10 cutout moments for 30 COSMOS galaxies (median |dPA| = 0.8 deg),
                      then carried onto the detector through the frame WCS
    flux_g/r/z     -> AB magnitude in the WCC band -> the Gaia-G-equivalent ``total_mag``
                      that gives the same e-/s through ``template``

Limits: Tractor ``PSF`` rows are dropped (also faint compact galaxies and
quasars that Gaia does not list); there is nothing below the Tractor depth
(r ~ 23.5-24); each galaxy is one Sersic profile however clumpy it is.
"""

import io

import numpy as np
from astropy.table import Table, vstack

from ._common import cache_dir as _cache_dir
from ._common import get_with_retry, sky_box

#: Native pixel scale of the Legacy Surveys images [arcsec].
PIXEL_ARCSEC = 0.262

CUTOUT_URL = "https://www.legacysurvey.org/viewer/fits-cutout"
TAP_URL = "https://datalab.noirlab.edu/tap"
#: Viewer catalog service: a second route to the Tractor rows when Data Lab is down.
VIEWER_CAT_URL = "https://www.legacysurvey.org/viewer/{layer}/cat.fits"

TRACTOR_COLUMNS = ["ra", "dec", "type", "shape_r", "shape_e1", "shape_e2", "sersic",
                   "flux_g", "flux_r", "flux_z", "mw_transmission_r"]

#: Margin beyond a frame's half-diagonal so galaxies centred just off the frame
#: still contribute their outskirts [arcsec].
QUERY_MARGIN_ARCSEC = 20.0

#: Tractor ``type`` -> Sersic index; None means "use the fitted ``sersic`` column".
TYPE_TO_N = {"EXP": 1.0, "REX": 1.0, "DEV": 4.0, "SER": None}

#: Largest ellipticity passed on (a thin edge-on disk, q = 0.05), and the Sersic index range.
MAX_ELLIP = 0.95
N_RANGE = (0.3, 6.2)

#: Legacy Surveys bands for each WCC filter. ``zwo:i`` has no band of its own
#: (DR10 has i only in the south), so it takes the geometric mean of r and z,
#: whose pivots (623, 913 nm) bracket it roughly symmetrically.
BAND_FLUXES = {
    "zwo:g": ("flux_g",),
    "zwo:r": ("flux_r",),
    "zwo:i": ("flux_r", "flux_z"),
    "zwo:z": ("flux_z",),
}


# ---------------------------------------------------------------- imaging


def fetch_cutout(ra, dec, size_arcsec, band="r", layer="ls-dr10", pixscale=PIXEL_ARCSEC, cache_dir=None):
    """Square Legacy Surveys cutout centred on (ra, dec): ``(data, wcs)``.

    `data` is in nanomaggies per pixel of `pixscale` arcsec (divide by
    ``pixscale**2`` for :mod:`wcc_sim.deepfields.images`' surface brightness);
    the viewer resamples to `pixscale`, so keep the native 0.262" unless a
    coarser overview is wanted.
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    npix = max(1, int(round(size_arcsec / pixscale)))
    path = _cache_dir(cache_dir) / f"ls_{layer}_{band}_{ra:.5f}_{dec:+.5f}_{npix}x{pixscale:.4f}.fits"
    if not path.exists():
        r = get_with_retry(CUTOUT_URL, timeout=120, params={
            "ra": ra, "dec": dec, "layer": layer, "pixscale": f"{pixscale:.5f}", "size": npix, "bands": band})
        r.raise_for_status()
        path.write_bytes(r.content)
    with fits.open(path) as hdul:
        data, header = hdul[0].data, hdul[0].header
        data = data[0] if data.ndim == 3 else data
        return np.asarray(data, dtype=float), WCS(header, naxis=2)


# ---------------------------------------------------------------- Tractor catalog


def _tractor_adql(table, ra, dec, radius_arcsec):
    """Box query (Data Lab's TAP rejects ADQL POINT/CIRCLE) on brick-primary sources."""
    ranges, (dec_lo, dec_hi) = sky_box(ra, dec, radius_arcsec)
    ra_clause = " OR ".join(f"ra BETWEEN {lo:.7f} AND {hi:.7f}" for lo, hi in ranges)
    return (f"SELECT {', '.join(TRACTOR_COLUMNS)} FROM {table} WHERE ({ra_clause}) "
            f"AND dec BETWEEN {dec_lo:.7f} AND {dec_hi:.7f} AND brick_primary = 1")


def _tractor_datalab(release, ra, dec, radius_arcsec, timeout):
    import pyvo
    import requests

    class TimeoutSession(requests.Session):
        # pyvo has no client-side timeout (run_sync's timeout= is a TAP parameter the
        # server ignores), so a hung gateway blocked a run for 10 minutes before a 504.
        def request(self, *args, **kwargs):
            kwargs.setdefault("timeout", timeout)
            return super().request(*args, **kwargs)

    svc = pyvo.dal.TAPService(TAP_URL, session=TimeoutSession())
    result = svc.run_sync(_tractor_adql(f"{release}.tractor", ra, dec, radius_arcsec)).to_table()
    result["type"] = np.char.strip(np.asarray(result["type"]).astype(str))
    return result


def _tractor_viewer(release, ra, dec, radius_arcsec, timeout):
    """The same box from the viewer's cat.fits (brick-primary rows, same columns)."""
    ranges, (dec_lo, dec_hi) = sky_box(ra, dec, radius_arcsec)
    url = VIEWER_CAT_URL.format(layer=release.replace("_", "-"))
    parts = []
    for ra_lo, ra_hi in ranges:
        r = get_with_retry(url, timeout=timeout, attempts=2, params={
            "ralo": f"{ra_lo:.7f}", "rahi": f"{ra_hi:.7f}", "declo": f"{dec_lo:.7f}", "dechi": f"{dec_hi:.7f}"})
        r.raise_for_status()
        tab = Table.read(io.BytesIO(r.content), format="fits")
        if "brick_primary" in tab.colnames:
            tab = tab[np.asarray(tab["brick_primary"], dtype=bool)]
        out = Table()
        for col in TRACTOR_COLUMNS:
            out[col] = (np.char.strip(np.asarray(tab[col]).astype(str)) if col == "type"
                        else np.asarray(tab[col], dtype=float))
        parts.append(out)
    return vstack(parts) if len(parts) > 1 else parts[0]


def fetch_tractor(ra, dec, radius_arcsec, release="ls_dr10", source="auto", timeout=60.0, cache_dir=None):
    """Tractor rows within a box of half-width `radius_arcsec` around (ra, dec).

    `source` is ``"datalab"`` (NOIRLab Astro Data Lab TAP), ``"viewer"`` (the
    legacysurvey.org catalog service) or ``"auto"``: Data Lab, then the viewer
    if it fails (with a warning). Each request has a client-side `timeout`
    [s]; ``meta["source"]`` records which service answered.
    """
    import warnings

    path = _cache_dir(cache_dir) / f"tractor_{release}_{ra:.5f}_{dec:+.5f}_{radius_arcsec:.1f}.ecsv"
    if path.exists():
        return Table.read(path, format="ascii.ecsv")
    order = {"auto": ("datalab", "viewer"), "datalab": ("datalab",), "viewer": ("viewer",)}
    if source not in order:
        raise ValueError(f"source must be one of {sorted(order)}, got {source!r}")
    fetchers = {"datalab": _tractor_datalab, "viewer": _tractor_viewer}
    errors = []
    for name in order[source]:
        try:
            result = fetchers[name](release, ra, dec, radius_arcsec, timeout)
        except Exception as err:            # network, gateway, parsing: try the next service
            errors.append(f"{name}: {type(err).__name__}: {str(err)[:150]}")
            continue
        if errors:
            warnings.warn(f"Tractor catalog came from {name} after: " + "; ".join(errors), UserWarning)
        result.meta["source"] = name
        result.write(path, format="ascii.ecsv", overwrite=True)
        return result
    raise RuntimeError("could not fetch the Tractor catalog:\n  " + "\n  ".join(errors))


# ---------------------------------------------------------------- Tractor galaxies as Sersic components


def ab_mag_in_band(table, sensorfilter):
    """AB magnitude of each Tractor row in a WCC band (observed, i.e. with Milky Way dust).

    Tractor fluxes are nanomaggies (AB = 22.5 - 2.5 log10 f) and are *not*
    corrected for Galactic extinction, which is what the telescope sees, so
    ``mw_transmission`` is left alone. Non-positive fluxes give ``inf``.
    """
    if sensorfilter not in BAND_FLUXES:
        raise ValueError(f"no Legacy Surveys band mapping for {sensorfilter!r}; "
                         f"supported: {sorted(BAND_FLUXES)}")
    cols = BAND_FLUXES[sensorfilter]
    flux = np.ones(len(table))
    for col in cols:
        flux = flux * np.clip(np.asarray(table[col], dtype=float), 0.0, None)
    flux = flux ** (1.0 / len(cols))
    with np.errstate(divide="ignore"):
        return np.where(flux > 0.0, 22.5 - 2.5 * np.log10(flux), np.inf)


def pixel_position_angle(frame, ra, dec, pa_east_of_north):
    """Major-axis angle CCW from the detector +x axis [deg], from a sky position angle (E of N).

    Steps 1 arcsec along the sky position angle and reads the displacement in
    detector pixels, so any detector rotation is handled by the frame's WCS.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    here = SkyCoord(ra * u.deg, dec * u.deg)
    there = here.directional_offset_by(pa_east_of_north * u.deg, 1.0 * u.arcsec)
    x0, y0 = frame.wcs.world_to_pixel(here)
    x1, y1 = frame.wcs.world_to_pixel(there)
    return np.degrees(np.arctan2(np.asarray(y1) - y0, np.asarray(x1) - x0)) % 180.0


def tractor_to_sersic(table, frame, sensorfilter, template="G2V", max_mag=None):
    """One :class:`wcc_sim.SersicComponent` per resolved Tractor source, and a truth table.

    `frame` is a :func:`wcc_sim.detector_frame` (its WCS orients the
    profiles); `max_mag` drops sources fainter than this AB magnitude in the
    WCC band.
    """
    from wcc_sim import SersicComponent
    from wcc_sim.starflux import REF_MAG, rate_for_ab, rate_for_spt

    if len(table) == 0:
        return [], Table()
    types = np.char.strip(np.asarray(table["type"]).astype(str))
    r_eff = np.asarray(table["shape_r"], dtype=float)
    m_ab = ab_mag_in_band(table, sensorfilter)
    keep = np.isin(types, list(TYPE_TO_N)) & np.isfinite(r_eff) & (r_eff > 0.0) & np.isfinite(m_ab)
    if max_mag is not None:
        keep &= m_ab <= max_mag
    t, types, r_eff, m_ab = table[keep], types[keep], r_eff[keep], m_ab[keep]

    e = np.hypot(np.asarray(t["shape_e1"], dtype=float), np.asarray(t["shape_e2"], dtype=float))
    ellip = np.clip(1.0 - (1.0 - e) / (1.0 + e), 0.0, MAX_ELLIP)
    pa_sky = (0.5 * np.degrees(np.arctan2(np.asarray(t["shape_e2"], dtype=float),
                                          np.asarray(t["shape_e1"], dtype=float)))) % 180.0
    ra, dec = np.asarray(t["ra"], dtype=float), np.asarray(t["dec"], dtype=float)
    pa_pix = pixel_position_angle(frame, ra, dec, pa_sky)
    n = np.array([np.nan if TYPE_TO_N[ty] is None else TYPE_TO_N[ty] for ty in types])
    fitted = np.isnan(n)
    n[fitted] = np.asarray(t["sersic"], dtype=float)[fitted]
    n = np.clip(n, *N_RANGE)

    # the same e-/s as an AB-flat source of m_ab, as the Gaia-G Vega magnitude
    # SersicComponent takes for this template
    rate_spt = rate_for_spt(template, sensorfilter)
    g_equiv = REF_MAG - 2.5 * np.log10(np.array([rate_for_ab(m, sensorfilter) for m in m_ab]) / rate_spt)

    comps = [SersicComponent(ra=float(ra[i]), dec=float(dec[i]), n=float(n[i]), r_eff_arcsec=float(r_eff[i]),
                             ellip=float(ellip[i]), pa_deg=float(pa_pix[i]), total_mag=float(g_equiv[i]),
                             template=template)
             for i in range(len(t))]
    truth = Table({"ra": ra, "dec": dec, "type": types, "n": n, "r_eff_arcsec": r_eff, "ellip": ellip,
                   "pa_sky_deg": pa_sky, "pa_pix_deg": pa_pix, "mag_ab_band": m_ab, "total_mag_G": g_equiv})
    return comps, truth


# ---------------------------------------------------------------- DESI spectra (secondary)


def _sparcl():
    try:
        from sparcl.client import SparclClient
    except ImportError as err:
        raise ImportError("DESI spectra need the NOIRLab SPARCL client: pip install sparclclient") from err
    return SparclClient()


def galaxy_spectra(ra, dec, radius_arcsec, data_release="DESI-DR1", spectypes=("GALAXY",), cache_dir=None):
    """DESI spectra within `radius_arcsec` of (ra, dec), as a table sorted by distance.

    Columns ``sparcl_id targetid ra dec redshift redshift_err spectype
    sep_arcsec``; a target observed more than once is listed once. Only where
    DESI has observed: GOODS-North is covered, GOODS-South (Dec -27.8) is not.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    names = ("sparcl_id", "targetid", "ra", "dec", "redshift", "redshift_err", "spectype")
    path = _cache_dir(cache_dir) / (f"desi_{data_release.lower()}_{'-'.join(spectypes).lower()}"
                                    f"_{ra:.5f}_{dec:+.5f}_{radius_arcsec:.1f}.ecsv")
    if path.exists():
        return Table.read(path, format="ascii.ecsv")
    ranges, (dec_lo, dec_hi) = sky_box(ra, dec, radius_arcsec)
    unique = {}
    for ra_lo, ra_hi in ranges:
        found = _sparcl().find(outfields=list(names), limit=5000, constraints={
            "data_release": [data_release], "ra": [ra_lo, ra_hi], "dec": [dec_lo, dec_hi]})
        for r in found.records:
            if r["spectype"] in spectypes:
                unique.setdefault(r["targetid"], r)
    if unique:
        table = Table(rows=[[r.get(n) for n in names] for r in unique.values()], names=names)
        table["sparcl_id"] = table["sparcl_id"].astype(str)
        table["sep_arcsec"] = SkyCoord(table["ra"] * u.deg, table["dec"] * u.deg).separation(
            SkyCoord(ra * u.deg, dec * u.deg)).arcsec
        table = table[table["sep_arcsec"] <= radius_arcsec]
        table.sort("sep_arcsec")
    else:
        table = Table(names=names + ("sep_arcsec",), dtype=[str, int, float, float, float, float, str, float])
    table.write(path, format="ascii.ecsv", overwrite=True)
    return table


def spectrum(sparcl_id, data_release="DESI-DR1", cache_dir=None):
    """One DESI spectrum: ``(wavelength [A], flux [1e-17 erg/cm2/s/A], ivar, model)``."""
    path = _cache_dir(cache_dir) / f"desi_{data_release.lower()}_spectrum_{sparcl_id}.fits"
    if not path.exists():
        out = _sparcl().retrieve(uuid_list=[str(sparcl_id)], include=["wavelength", "flux", "ivar", "model"],
                                 dataset_list=[data_release])
        if not out.records:
            raise ValueError(f"no DESI spectrum with sparcl_id {sparcl_id}")
        r = out.records[0]
        Table({k: np.asarray(r[k], float) for k in ("wavelength", "flux", "ivar", "model")}).write(path)
    t = Table.read(path)
    return tuple(np.asarray(t[k], float) for k in ("wavelength", "flux", "ivar", "model"))
