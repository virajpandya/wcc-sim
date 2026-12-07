"""Deep fields from existing imaging: HST and DESI data of real fields as WCC sources and references.

A WCC deep field can be simulated from what a field really contains, instead
of from smooth model galaxies: HST pixels go in as an
:class:`wcc_sim.ImageComponent`, or the galaxies of a ground-based catalog as
:class:`wcc_sim.SersicComponent` profiles. The same data serve as the
references the simulated frame is compared with.

=====================  ===================================================================
module                 content
=====================  ===================================================================
:mod:`.hst`            CANDELS, UVCANDELS and GOODS cutouts by byte-range reads, exposure
                       times, an HST cutout as an ``ImageComponent``, the 3D-HST catalog
:mod:`.desi`           DESI Legacy Imaging Surveys cutouts and Tractor catalog, Tractor
                       galaxies as ``SersicComponent``\\ s, DESI spectra
:mod:`.images`         one surface-brightness unit (nanomaggies/arcsec^2), binning and
                       regridding, sky subtraction, colour and greyscale pictures
=====================  ===================================================================

    from wcc_sim import simulate_field, empty_catalog
    from wcc_sim.deepfields import hst
    data, wcs, zp_ab, _ = hst.fetch_candels_cutout(ra, dec, 52.0, 35.0, "f606w", field="goods-n")
    t = hst.exposure_time("goods-n", "f606w", ra, dec, 52.0, 35.0)
    field = simulate_field(ra, dec, sensorfilter="zwo:r", exptime=t, extended_sources=[hst.image_component(
        data, wcs, zp_ab)], catalog=empty_catalog(), shape=(2048, 3072))

Downloads are cached in ``~/.cache/wcc_sim/deepfields`` (:func:`cache_dir`;
``$WCC_SIM_DEEPFIELDS_CACHE`` or ``cache_dir=`` move it). Network access is
needed on first use; regridding needs ``reproject`` (``pip install
wcc-sim[galaxies]``) and DESI spectra ``sparclclient``.
"""

from ._common import cache_dir, match_catalog  # noqa: F401
