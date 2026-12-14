"""
Projections, phase diagrams and maps.

The projections spread each element over its own size (:func:`project_adaptive`)
with the projected cubic-spline kernel of compact support h (the SPH convention):
a gas cell gets h = 2.5 x its radius (3V/4pi)^(1/3), a star particle h = the
distance to its 16th-nearest star.  Large diffuse CGM cells then fill the space
they occupy instead of showing up as isolated pixel-sized squares, the small
cells of the disc keep the fine structure, and nothing spreads beyond h, so
edges stay sharp.  It is not a Voronoi ray-trace, but it conserves mass and is
fast.  :func:`project` (point deposit) remains for callers that have no sizes.

Two frames: the *jet frame* (fig 12; z along the BH's axis, for the outflow
check) and the *galaxy frame* (fig 20; z along the galaxy's own spin, for
face-on and edge-on views of the disc, see :func:`galaxy_axis`).

The most useful view for this branch is the *jet frame*: rotate so the black
hole's angular-momentum axis is vertical, then look edge-on.  A working
bipolar model shows two hot, fast, low-density lobes above and below a dense
equatorial disc; an isotropic one shows a round blob.
"""

from __future__ import annotations

import numpy as np

from . import arepo_io as io
from .plotstyle import COMPONENT_COLORS as C
from .plotstyle import LogNorm, PALETTE, label_panel, plt, savefig

try:
    from scipy.ndimage import gaussian_filter

    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover
    _HAVE_SCIPY = False


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def rotation_to_axis(axis):
    """Rotation matrix taking ``axis`` to +z.

    Rows are the new basis vectors, so ``R @ r`` expresses ``r`` in the frame
    where the jet points along z.  Degenerate when ``axis`` is already +-z,
    which is handled by picking an arbitrary perpendicular.
    """
    n = np.asarray(axis, dtype=np.float64)
    n = n / np.linalg.norm(n)
    # Pick any vector not parallel to n.
    tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(tmp, n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.vstack([e1, e2, n])


def to_frame(rel, axis=None):
    """Express positions/velocities in the jet frame (z along ``axis``)."""
    if axis is None:
        return rel
    return rel @ rotation_to_axis(axis).T


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def project(pos_kpc, weights, extent_kpc, npix=400, depth_kpc=None, plane=(0, 1), normal=2, smooth_px=0.8, values=None):
    """Deposit into a 2D grid, returning (image, extent).

    ``values=None``  -> the image is the summed weight per pixel divided by the
                        pixel area, i.e. a surface density in [weight]/kpc^2.
    ``values`` given -> the image is the weight-weighted mean of ``values``,
                        which is how you make a mass-weighted temperature map.
    """
    x = pos_kpc[:, plane[0]]
    y = pos_kpc[:, plane[1]]
    sel = (np.abs(x) <= extent_kpc) & (np.abs(y) <= extent_kpc)
    if depth_kpc is not None:
        sel &= np.abs(pos_kpc[:, normal]) <= depth_kpc
    if sel.sum() == 0:
        return np.full((npix, npix), np.nan), (-extent_kpc, extent_kpc, -extent_kpc, extent_kpc)

    bins = np.linspace(-extent_kpc, extent_kpc, npix + 1)
    w = np.asarray(weights)[sel]
    H, _, _ = np.histogram2d(x[sel], y[sel], bins=[bins, bins], weights=w)

    if values is None:
        px = (2.0 * extent_kpc / npix) ** 2
        img = H.T / px
    else:
        V, _, _ = np.histogram2d(x[sel], y[sel], bins=[bins, bins], weights=w * np.asarray(values)[sel])
        with np.errstate(invalid="ignore", divide="ignore"):
            img = np.where(H.T > 0, V.T / H.T, np.nan)

    if smooth_px and _HAVE_SCIPY:
        if values is None:
            img = gaussian_filter(img, smooth_px)
        else:
            num = gaussian_filter(np.nan_to_num(V.T), smooth_px)
            den = gaussian_filter(H.T, smooth_px)
            with np.errstate(invalid="ignore", divide="ignore"):
                img = np.where(den > 0, num / den, np.nan)

    return img, (-extent_kpc, extent_kpc, -extent_kpc, extent_kpc)


#: cubic-spline smoothing lengths (compact support h, the Arepo/Gadget convention):
#: a gas cell gets h = GAS_HSML_FAC x its radius (3V/4pi)^(1/3) -- about 16
#: cells inside the kernel sphere; a star gets h = distance to its STAR_KNN-th
#: nearest star
GAS_HSML_FAC = 2.5
STAR_KNN = 16
#: width of the smoothing-length classes in log10 h (the kernel of a class is
#: drawn at the geometric mean h of its members, so h is off by < 7 %)
H_CLASS_DEX = 0.03


def _spline_profile(n=401, nz=2001):
    """Line-of-sight integral of the 3D cubic spline of support 1, against the
    projected radius q = R/h (unnormalised; the stamps are normalised)."""
    q = np.linspace(0.0, 1.0, n)
    z = np.linspace(0.0, 1.0, nz)
    r = np.hypot(q[:, None], z[None, :])
    w = np.where(r < 0.5, 1.0 - 6.0 * r ** 2 + 6.0 * r ** 3, np.where(r < 1.0, 2.0 * (1.0 - r) ** 3, 0.0))
    return q, np.trapezoid(w, z, axis=1)


_SPL_Q, _SPL_F = _spline_profile()


def spline_stamp(h_px, sub=None):
    """Unit-sum image of the projected cubic spline of support ``h_px`` pixels.
    Each pixel is sampled ``sub`` x ``sub`` times so kernels of a few pixels are
    not aliased; by default 4 x 4 below 8 px and once per pixel above (a wide
    kernel is smooth on the pixel scale, and sub-sampling it costs sub^2)."""
    if sub is None:
        sub = 4 if h_px < 8.0 else 1
    r = int(np.ceil(h_px))
    off = (np.arange(sub) + 0.5) / sub - 0.5
    g = (np.arange(-r, r + 1)[:, None] + off[None, :]).ravel()
    R = np.hypot(g[:, None], g[None, :]) / h_px
    k = np.interp(R, _SPL_Q, _SPL_F, right=0.0)
    k = k.reshape(2 * r + 1, sub, 2 * r + 1, sub).sum(axis=(1, 3))
    return k / k.sum()


def project_adaptive(pos_kpc, weights, size_kpc, extent_kpc, npix=400, depth_kpc=None, plane=(0, 1), normal=2,
                     values=None, kernel="spline", max_h_frac=1.0):
    """Deposit each element over its own size.  Same return convention as
    :func:`project`; without scipy it falls back to :func:`project`.

    ``kernel='spline'`` (default): the projected cubic spline of compact
    support ``size_kpc`` = h, the SPH convention -- sharp edges, nothing beyond
    h.  Elements are grouped in classes of h ``H_CLASS_DEX`` wide; each class is
    histogrammed and convolved once with its kernel.  Elements with h below half
    a pixel go straight to their pixel.  h is capped at ``max_h_frac`` x the
    frame width (a huge CGM cell cannot make the image larger).

    ``kernel='gauss'``: a Gaussian of width ``size_kpc`` (the earlier scheme,
    sqrt(2) classes, kept for comparison).

    Elements outside the frame whose kernels reach into it are included, so the
    frame is complete; mass is conserved for elements whose kernel lies inside.
    """
    if not _HAVE_SCIPY:
        return project(pos_kpc, weights, extent_kpc, npix, depth_kpc, plane, normal, values=values)
    from scipy.signal import fftconvolve

    ext_out = (-extent_kpc, extent_kpc, -extent_kpc, extent_kpc)
    px = 2.0 * extent_kpc / npix
    x, y = pos_kpc[:, plane[0]], pos_kpc[:, plane[1]]
    h = np.asarray(size_kpc, dtype=np.float64) * np.ones(len(x))
    if kernel == "spline":
        h_px = np.minimum(h / px, max_h_frac * npix)
        reach = h_px                                          # compact support
    elif kernel == "gauss":
        h_px = np.maximum(h / px, 0.5)
        reach = 3.0 * h_px                                    # gaussian_filter truncate=3
    else:
        raise ValueError("kernel must be 'spline' or 'gauss'")
    sel = (np.abs(x) - reach * px <= extent_kpc) & (np.abs(y) - reach * px <= extent_kpc)
    if depth_kpc is not None:
        sel &= np.abs(pos_kpc[:, normal]) <= depth_kpc
    if not sel.any():
        return np.full((npix, npix), np.nan), ext_out
    x, y, h_px = x[sel], y[sel], h_px[sel]
    w = np.asarray(weights, dtype=np.float64)[sel]
    v = None if values is None else np.asarray(values, dtype=np.float64)[sel]

    P = int(np.ceil(reach[sel].max())) + 1                     # padding, pixels
    n = npix + 2 * P
    lo = -extent_kpc - P * px
    ix = np.floor((x - lo) / px).astype(np.int64)
    iy = np.floor((y - lo) / px).astype(np.int64)
    inside = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    ix, iy, h_px, w = ix[inside], iy[inside], h_px[inside], w[inside]
    v = v[inside] if v is not None else None
    flat = iy * n + ix                                        # row = y, column = x

    def layer(m, wt):
        return np.bincount(flat[m], weights=wt[m], minlength=n * n).reshape(n, n)

    den = np.zeros((n, n))
    num = np.zeros((n, n)) if v is not None else None
    wv = w * v if v is not None else None
    if kernel == "spline":
        point = h_px < 0.5
        if point.any():
            den += layer(point, w)
            if v is not None:
                num += layer(point, wv)
        big = ~point
        if big.any():
            lh = np.log10(h_px[big])
            cls = np.floor(lh / H_CLASS_DEX).astype(np.int64)
            idx = np.nonzero(big)[0]
            for c in np.unique(cls):
                m = np.zeros(len(h_px), dtype=bool)
                m[idx[cls == c]] = True
                st = spline_stamp(10.0 ** lh[cls == c].mean())          # geometric mean h of the class
                den += fftconvolve(layer(m, w), st, mode="same")
                if v is not None:
                    num += fftconvolve(layer(m, wv), st, mode="same")
        # FFT round-off leaves ~1e-16 x peak (of either sign) where no kernel reaches
        den[den < 1e-12 * den.max()] = 0.0
    else:
        cls = np.floor(2.0 * np.log2(h_px / 0.5)).astype(int)
        for c in np.unique(cls):
            m = cls == c
            s_px = 0.5 * 2.0 ** ((c + 0.5) / 2.0)
            den += gaussian_filter(layer(m, w), s_px, mode="constant", truncate=3.0)
            if v is not None:
                num += gaussian_filter(layer(m, wv), s_px, mode="constant", truncate=3.0)

    den = den[P:P + npix, P:P + npix]
    if v is None:
        return den / px ** 2, ext_out
    num = num[P:P + npix, P:P + npix]
    floor = 1e-6 * den.max() if den.size and den.max() > 0 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > floor, num / den, np.nan), ext_out


def gas_cell_radius_kpc(gas, units, a):
    """Physical radius (3V/4pi)^(1/3) of each gas cell, from Masses/Density."""
    vol = np.asarray(gas["Masses"], dtype=np.float64) / np.maximum(np.asarray(gas["Density"], dtype=np.float64), 1e-300)
    return (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0) * units.length_to_kpc(a)


def gas_hsml_kpc(gas, units, a):
    """Cubic-spline smoothing length of each gas cell: GAS_HSML_FAC x its radius."""
    return GAS_HSML_FAC * gas_cell_radius_kpc(gas, units, a)


def star_smoothing_kpc(pos_kpc, k=STAR_KNN):
    """Cubic-spline smoothing length of each star: the distance to its k-th
    nearest star (physical kpc), so dense clusters stay compact.  A fixed
    0.1 kpc without scipy."""
    n = len(pos_kpc)
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return np.full(n, 0.1)
    if n < 2:
        return np.full(n, 0.1)
    d, _ = cKDTree(pos_kpc).query(pos_kpc, k=min(k + 1, n))
    return np.atleast_2d(d)[:, -1]


def stellar_half_mass_radius_kpc(snap):
    """3D stellar half-mass radius of the target galaxy (Subfind
    ``SubhaloHalfmassRadType[4]``), physical kpc; None without a catalogue."""
    try:
        from . import catalog

        cat = catalog.load(snap)
        j = cat.target_index() if cat is not None else None
        hr = cat.s("halfmassradtype") if j is not None else None
        if hr is not None and np.asarray(hr)[j, io.PT_STAR] > 0:
            return float(np.asarray(hr)[j, io.PT_STAR]) * snap.units.length_to_kpc(snap.a)
    except Exception:
        pass
    return None


#: fig 20 frame: half-width = GALAXY_VIEW_NRH stellar half-mass radii -- the
#: same sphere the spin axis is measured in -- clamped to this range (kpc)
GALAXY_VIEW_NRH = 3.0
GALAXY_VIEW_RANGE_KPC = (0.1, 20.0)


def galaxy_view_extent_kpc(snap, fallback_kpc=20.0):
    """Half-width of the fig 20 frame and a label saying where it came from."""
    rh = stellar_half_mass_radius_kpc(snap)
    if not rh:
        return fallback_kpc, "%.3g kpc (no stellar half-mass radius; --extent)" % fallback_kpc
    lo, hi = GALAXY_VIEW_RANGE_KPC
    e = float(np.clip(GALAXY_VIEW_NRH * rh, lo, hi))
    tag = "" if lo < GALAXY_VIEW_NRH * rh < hi else ", clamped to %g-%g kpc" % (lo, hi)
    return e, "%.3g kpc = %g r$_{1/2,\\star}$ (r$_{1/2,\\star}$ = %.3g kpc%s)" % (e, GALAXY_VIEW_NRH, rh, tag)


def galaxy_axis(snap, centre, radius_kpc=None, coherence_min=0.2):
    """The galaxy's own spin axis, for face-on / edge-on views.

    J = sum m (r x v) of the **stars** within ``radius_kpc`` (default: three
    stellar half-mass radii of the target galaxy from Subfind, else 10 kpc).
    If the stars do not rotate coherently -- |sum m r x v| / sum m |r x v| below
    ``coherence_min``, a dispersion-dominated body with no disc -- the cold gas
    (T < 3e4 K) is used instead.  Returns ``(axis, info)``; axis None when
    neither works.
    """
    u, a = snap.units, snap.a
    L = u.length_to_kpc(a)
    if radius_kpc is None:
        rh = stellar_half_mass_radius_kpc(snap)
        radius_kpc = 3.0 * rh if rh else 10.0

    def spin(pt, extra=None):
        d = snap.part(pt, ["Coordinates", "Masses", "Velocities"] + (extra or []))
        if not d.get("count") or "Velocities" not in d:
            return None, 0.0, 0
        rel = io.periodic_delta(d["Coordinates"], centre, snap.boxsize) * L
        sel = np.linalg.norm(rel, axis=1) <= radius_kpc
        if pt == io.PT_GAS and "InternalEnergy" in d:
            T = u.temperature(d["InternalEnergy"], d.get("ElectronAbundance"))
            sel &= T < 3e4
        if sel.sum() < 20:
            return None, 0.0, int(sel.sum())
        m = d["Masses"][sel]
        v = d["Velocities"][sel] - np.average(d["Velocities"][sel], axis=0, weights=m)
        jj = np.cross(rel[sel], v) * m[:, None]
        J = jj.sum(axis=0)
        coh = float(np.linalg.norm(J) / max(np.linalg.norm(jj, axis=1).sum(), 1e-300))
        return (J / np.linalg.norm(J) if np.linalg.norm(J) > 0 else None), coh, int(sel.sum())

    ax_s, coh_s, n_s = spin(io.PT_STAR)
    if ax_s is not None and coh_s >= coherence_min:
        return ax_s, {"from": "stars", "coherence": coh_s, "n": n_s, "radius_kpc": radius_kpc}
    ax_g, coh_g, n_g = spin(io.PT_GAS, ["InternalEnergy", "ElectronAbundance"])
    if ax_g is not None and coh_g >= coherence_min:
        return ax_g, {"from": "cold gas", "coherence": coh_g, "n": n_g, "radius_kpc": radius_kpc,
                      "stars_coherence": coh_s}
    if ax_s is not None:
        return ax_s, {"from": "stars (weak rotation)", "coherence": coh_s, "n": n_s, "radius_kpc": radius_kpc}
    return None, {"from": None, "radius_kpc": radius_kpc}


#: fig 20 young-star row: stars younger than this
YOUNG_MYR = 10.0


def galaxy_view_rows(snap, centre, extent_kpc, R=None, young_myr=YOUNG_MYR, spectra_dir=None, uv_recipe="point"):
    """The rows of fig 20 as ``(label, positions, weights, h, colour-bar label)``
    in the frame rotated by ``R``, plus notes on rows left out."""
    from . import uv

    u, a = snap.units, snap.a
    L = u.length_to_kpc(a)
    R = np.eye(3) if R is None else R
    sig_star = r"$\Sigma_\star$ [M$_\odot$ kpc$^{-2}$]"
    rows, notes = [], []          # rows: (label, positions, weights, h, colour-bar label)
    st = snap.part(io.PT_STAR, uv.stars_with_uv_fields())
    if st.get("count"):
        rel = io.periodic_delta(st["Coordinates"], centre, snap.boxsize) * L
        # the frame is a cube of half-width extent (any orientation: within
        # sqrt(3) extent); the margin keeps the k-NN distances right at its edge
        near = np.linalg.norm(rel, axis=1) <= 3.0 * extent_kpc
        if "GFM_StellarFormationTime" in st:
            tform = np.asarray(st["GFM_StellarFormationTime"], dtype=np.float64)
            near &= tform > 0                                   # wind particles are not stars
        rel = rel[near] @ R.T
        mst = st["Masses"][near] * u.mass_to_msun
        h_all = star_smoothing_kpc(rel)
        rows.append(("all stars", rel, mst, h_all, sig_star))

        if "GFM_StellarFormationTime" in st:
            age_myr = (snap.age_gyr - u.age_gyr(tform[near])) * 1e3
            yng = age_myr < young_myr
            if yng.sum() > STAR_KNN:
                rows.append(("stars < %g Myr" % young_myr, rel[yng], mst[yng], star_smoothing_kpc(rel[yng]), sig_star))
            else:
                notes.append("%d stars < %g Myr: young row left out" % (int(yng.sum()), young_myr))

            lnu, why = uv.star_l_nu(snap, {k: np.asarray(v)[near] for k, v in st.items()
                                               if k not in ("count",) and np.ndim(v) > 0 and len(v) == len(near)},
                                        spectra_dir, recipe=uv_recipe)
            if lnu is not None and np.any(lnu > 0):
                rows.append(("intrinsic UV 1500 $\\AA$", rel, lnu, h_all,
                             r"$\Sigma_{\rm UV}$ [erg s$^{-1}$ Hz$^{-1}$ kpc$^{-2}$]"))
                notes += ["UV: " + n.strip() for n in why.split(";") if "get no UV" in n]   # a skipped table
                notes.append("UV: " + ("L_nu at 1500 A" if uv_recipe == "point" else "1490-1510 A average (AREPO)"))
            else:
                notes.append("UV row left out: %s" % (why if lnu is None else "no star emits"))
        else:
            notes.append("no GFM_StellarFormationTime: young and UV rows left out")
    gas = snap.part(io.PT_GAS, ["Coordinates", "Masses", "Density"])
    if gas.get("count"):
        rel = io.periodic_delta(gas["Coordinates"], centre, snap.boxsize) * L
        hgas = gas_hsml_kpc(gas, u, a)
        near = np.linalg.norm(rel, axis=1) - hgas <= np.sqrt(3.0) * extent_kpc   # kernel reaches the cube
        rows.append(("gas", rel[near] @ R.T, gas["Masses"][near] * u.mass_to_msun, hgas[near],
                     r"$\Sigma_{\rm gas}$ [M$_\odot$ kpc$^{-2}$]"))
    return rows, notes


def _shared(snap, key, compute):
    """Figs 20 and 21 use the same spin axis, rows and images of one snapshot:
    compute each once and keep it on the snapshot."""
    cache = getattr(snap, "_cache", None)
    if cache is None:
        return compute()
    key = ("galaxy_view",) + key
    if key not in cache:
        cache[key] = compute()
    return cache[key]


def _view_setup(snap, centre, extent_kpc, axis, young_myr, spectra_dir, uv_recipe):
    """(axis, info, R, rows, notes, row key) shared by figs 20 and 21."""
    c = tuple(np.asarray(centre, dtype=np.float64).tolist())
    info = {"from": "given"}
    if axis is None:
        axis, info = _shared(snap, ("axis", c), lambda: galaxy_axis(snap, centre))
    R = rotation_to_axis(axis) if axis is not None else np.eye(3)
    from . import uv

    p2, p3, _ = uv.table_paths(snap, spectra_dir)          # the tables in use are part of the key
    rkey = (c, float(extent_kpc), tuple(np.round(R, 12).ravel().tolist()), float(young_myr), p2, p3, uv_recipe)
    rows, notes = _shared(snap, ("rows",) + rkey,
                          lambda: galaxy_view_rows(snap, centre, extent_kpc, R, young_myr, spectra_dir, uv_recipe))
    return axis, info, R, rows, notes, rkey


def _row_images(snap, rkey, row, extent_kpc, npix):
    """Face-on and edge-on images of one row (shared by figs 20 and 21)."""
    name, rel, w, h = row[:4]
    return [_shared(snap, ("img",) + rkey + (name, pl, npix),
                    lambda pl=pl, nm=nm: project_adaptive(rel, w, h, extent_kpc, npix, depth_kpc=extent_kpc,
                                                          plane=pl, normal=nm)[0])
            for pl, nm in (((0, 1), 2), ((0, 2), 1))]


def plot_galaxy_view(snap, centre, outpath, extent_kpc=None, npix=400, title=None, axis=None, fallback_kpc=20.0,
                     young_myr=YOUNG_MYR, spectra_dir=None, uv_recipe="point"):
    """Fig 20: the galaxy face-on (left) and edge-on (right) in the frame of its
    own spin (:func:`galaxy_axis`).  Rows: all stars (mass), stars younger than
    ``young_myr`` (mass), all stars' intrinsic UV at 1500 A (:mod:`uv`, the
    run's own spectrum tables), gas (mass).  Each element is spread with the
    cubic-spline kernel over its own size; for the young row the k-NN distance is
    taken among the young stars only.  Empty or very faint pixels are white.
    A row that cannot be made (no young stars, no spectrum tables) is left out
    and the reason is given in the title.

    ``extent_kpc`` is the half-width of the frame (the slab is as deep as it is
    wide).  None (default) scales it to the galaxy: :func:`galaxy_view_extent_kpc`,
    3 stellar half-mass radii.  At z ~ 10 that is a few hundred pc, where a
    fixed 20 kpc would show the whole halo."""
    if extent_kpc is None:
        extent_kpc, scale = galaxy_view_extent_kpc(snap, fallback_kpc)
    else:
        scale = "%.3g kpc (set by hand)" % extent_kpc
    axis, info, R, rows, notes, rkey = _view_setup(snap, centre, extent_kpc, axis, young_myr, spectra_dir, uv_recipe)
    frame = ("galaxy frame, spin from %s within %.3g kpc" % (info["from"], info.get("radius_kpc", np.nan))
             if axis is not None else "simulation frame (no galaxy spin found)")
    if not rows:
        return None

    bg, fg = "black", "white"
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(bg)
    cmap.set_under(bg)
    unit, f = ("pc", 1e3) if extent_kpc < 1.0 else ("kpc", 1.0)
    ext = (-f * extent_kpc, f * extent_kpc, -f * extent_kpc, f * extent_kpc)
    bar = scale_bar_length(2.0 * f * extent_kpc)
    nrow = len(rows)
    fig, ax = plt.subplots(nrow, 2, figsize=(8.0, 4.0 * nrow + 0.7), squeeze=False, facecolor=bg,
                           gridspec_kw=dict(wspace=0.015, hspace=0.015, left=0.01, right=0.99, bottom=0.01,
                                            top=1.0 - 0.7 / (4.0 * nrow + 0.7)))
    for i, row in enumerate(rows):
        name, cbl = row[0], row[4]
        imgs = _row_images(snap, rkey, row, extent_kpc, npix)
        if unit == "pc":                                     # surface densities per pc^2 on pc-sized frames
            imgs = [im * 1e-6 for im in imgs]
            cbl = cbl.replace("kpc$^{-2}$", "pc$^{-2}$")
        vmax = max(np.nanpercentile(im[im > 0], 99.9) if (im > 0).any() else 1.0 for im in imgs)
        norm = LogNorm(vmin=vmax * 1e-4, vmax=vmax)
        for j, (img, vname) in enumerate(zip(imgs, ("face-on", "edge-on"))):
            im = ax[i, j].imshow(np.where(img > 0, img, np.nan), origin="lower", extent=ext, norm=norm, cmap=cmap)
            dark_panel(ax[i, j], "%s, %s" % (name, vname), bar, unit, ext, spin_arrow=(j == 1 and axis is not None),
                       bg=bg, fg=fg)
        inset_colorbar(fig, ax[i, 0], im, cbl, color=fg)
    head = "%s   z = %.2f   (%s)\nhalf-width %s%s" % (title or "", snap.z, frame, scale, "".join("\n" + n for n in notes))
    fig.suptitle(head, y=0.998, fontsize=8, color=fg, va="top")
    return savefig(fig, outpath, facecolor=bg)


def dark_panel(ax, label, bar, unit, extent, spin_arrow=False, bg="black", fg="white"):
    """Map panel without axes: background, label (lower right), scale bar (lower
    left) and, for edge-on views, an arrow along the spin axis (up)."""
    ax.set_facecolor(bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    label_panel(ax, label, loc="lower right", color=fg, stroke=True)
    draw_scale_bar(ax, bar, unit, extent, color=fg)
    if spin_arrow:
        ax.annotate("", xy=(0.94, 0.80), xytext=(0.94, 0.62), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=fg, lw=1.2))
        ax.text(0.915, 0.71, r"$\vec J$", transform=ax.transAxes, color=fg, ha="right", va="center", fontsize=9)


def uv_overlay_rgba(uv_img, top, dex, cmap):
    """RGBA image of a UV map for drawing over the gas: colour and opacity both
    rise linearly in log Sigma_UV from ``top - dex`` (transparent) to ``top``
    (opaque).  Returns (rgba, log10 map with empty pixels set below the range)."""
    with np.errstate(divide="ignore"):
        lv = np.where(uv_img > 0, np.log10(np.where(uv_img > 0, uv_img, 1.0)), top - dex - 1.0)
    x = np.clip((lv - (top - dex)) / dex, 0.0, 1.0)
    rgba = cmap(x)
    rgba[..., 3] = x
    return rgba, lv


def plot_gas_uv(snap, centre, outpath, extent_kpc=None, npix=400, title=None, axis=None, fallback_kpc=20.0,
                spectra_dir=None, gas_dex=3.0, uv_dex=4.0, uv_recipe="point"):
    """Fig 21: gas surface density in grey with the stars' intrinsic UV (1500 A)
    on top, face-on and edge-on in the galaxy frame, same frame and kernels as
    fig 20.  The UV colour and opacity rise with log Sigma_UV over the brightest
    ``uv_dex`` decades (fainter UV is transparent, so the gas shows through);
    thin contours mark each decade.  The gas shows ``gas_dex`` decades.
    Returns None (with a printed reason) when the run has no UV."""
    if extent_kpc is None:
        extent_kpc, scale = galaxy_view_extent_kpc(snap, fallback_kpc)
    else:
        scale = "%.3g kpc (set by hand)" % extent_kpc
    axis, info, R, rows, notes, rkey = _view_setup(snap, centre, extent_kpc, axis, YOUNG_MYR, spectra_dir, uv_recipe)
    frame = ("galaxy frame, spin from %s within %.3g kpc" % (info["from"], info.get("radius_kpc", np.nan))
             if axis is not None else "simulation frame (no galaxy spin found)")
    byname = {r[0]: r for r in rows}
    gas = byname.get("gas")
    uvr = next((r for r in rows if "UV" in r[0]), None)
    if gas is None or uvr is None:
        print("  [maps] gas + UV overlay skipped: %s" % ("no gas" if gas is None else "; ".join(
            n for n in notes if "UV" in n) or "no UV"))
        return None

    bg, fg = "black", "white"
    unit, f = ("pc", 1e3) if extent_kpc < 1.0 else ("kpc", 1.0)
    per = 1e-6 if unit == "pc" else 1.0
    area = "pc$^{-2}$" if unit == "pc" else "kpc$^{-2}$"
    ext = (-f * extent_kpc, f * extent_kpc, -f * extent_kpc, f * extent_kpc)
    bar = scale_bar_length(2.0 * f * extent_kpc)
    views = (((0, 1), 2, "face-on"), ((0, 2), 1, "edge-on"))
    gimg = [im * per for im in _row_images(snap, rkey, gas, extent_kpc, npix)]
    uimg = [im * per for im in _row_images(snap, rkey, uvr, extent_kpc, npix)]
    gtop = max(np.nanpercentile(g[g > 0], 99.9) if (g > 0).any() else 1.0 for g in gimg)
    utop = np.log10(max(np.nanpercentile(u_[u_ > 0], 99.9) if (u_ > 0).any() else 1.0 for u_ in uimg))
    gnorm = LogNorm(vmin=gtop * 10 ** -gas_dex, vmax=gtop)
    grey = plt.get_cmap("gray").copy()
    grey.set_bad(bg)
    grey.set_under(bg)
    warm = plt.get_cmap("inferno")
    levels = np.arange(np.ceil(utop - uv_dex), utop + 1e-9, 1.0)

    fig, ax = plt.subplots(1, 2, figsize=(8.0, 4.7), squeeze=False, facecolor=bg,
                           gridspec_kw=dict(wspace=0.015, left=0.01, right=0.99, bottom=0.01, top=0.85))
    for j, (g, u_, (_, _, vname)) in enumerate(zip(gimg, uimg, views)):
        a_ = ax[0, j]
        gi = a_.imshow(np.where(g > 0, g, np.nan), origin="lower", extent=ext, norm=gnorm, cmap=grey)
        rgba, lv = uv_overlay_rgba(u_, utop, uv_dex, warm)
        a_.imshow(rgba, origin="lower", extent=ext)
        if len(levels):
            a_.contour(lv, levels=levels, extent=ext, origin="lower", colors=[warm(0.85)], linewidths=0.35, alpha=0.7)
        dark_panel(a_, "gas + UV, %s" % vname, bar, unit, ext, spin_arrow=(j == 1 and axis is not None), bg=bg, fg=fg)
    inset_colorbar(fig, ax[0, 0], gi, r"$\Sigma_{\rm gas}$ [M$_\odot$ %s]" % area, color=fg)
    um = plt.cm.ScalarMappable(norm=LogNorm(vmin=10 ** (utop - uv_dex), vmax=10 ** utop), cmap=warm)
    inset_colorbar(fig, ax[0, 0], um, r"$\Sigma_{\rm UV,1500}$ [erg s$^{-1}$ Hz$^{-1}$ %s]" % area,
                   color=fg, bounds=(0.05, 0.75, 0.45, 0.028))
    head = ("%s   z = %.2f   (%s)\nhalf-width %s;  intrinsic UV, no dust;  UV contours: one per dex%s"
            % (title or "", snap.z, frame, scale, "".join("\n" + n for n in notes if n.startswith("UV: "))))
    fig.suptitle(head, y=0.995, fontsize=8, color=fg, va="top")
    return savefig(fig, outpath, facecolor=bg)


#: fig 26 frame: half-width = HALO_VIEW_FRAC_R200 x R200c of the target galaxy's
#: host halo -- about 35 kpc for a Milky-Way halo at z = 0, so the DM halo and
#: the gas around the disc are in the frame, not only the stellar body of fig 20.
HALO_VIEW_FRAC_R200 = 0.15

#: fig 26 rows: (label, colour map, colour-bar quantity)
HALO_VIEW_ROWS = (
    ("gas", "inferno", r"$\Sigma_{\rm gas}$"),
    ("stars", "gray", r"$\Sigma_\star$"),
    ("dark matter", "viridis", r"$\Sigma_{\rm DM}$"),
)


def halo_view_extent_kpc(snap, fallback_kpc=20.0):
    """Half-width of fig 26 (physical kpc) and a description: HALO_VIEW_FRAC_R200
    x R200c of the host halo of the target galaxy (Subfind).  ``fallback_kpc``
    without a catalogue or R200c."""
    r200 = None
    try:
        from . import catalog

        cat = catalog.load(snap)
        j = cat.target_index() if cat is not None else None
        r200 = cat.properties(j).get("r200c_kpc") if j is not None else None
    except Exception:
        r200 = None
    if not r200 or not r200 > 0:
        return fallback_kpc, "%.3g kpc (no R$_{200c}$ in the catalogue; --extent)" % fallback_kpc
    e = HALO_VIEW_FRAC_R200 * r200
    return e, "%.3g kpc = %g R$_{200c}$ (R$_{200c}$ = %.3g kpc)" % (e, HALO_VIEW_FRAC_R200, r200)


def halo_view_rows(snap, centre, extent_kpc, R=None):
    """The rows of fig 26 as ``(label, positions, weights, h)`` in the frame
    rotated by ``R``, plus notes on rows left out.  Gas cells are spread over
    their own size (as fig 20); star and high-resolution DM particles over the
    distance to their STAR_KNN-th nearest neighbour of the same kind."""
    u, a = snap.units, snap.a
    L = u.length_to_kpc(a)
    R = np.eye(3) if R is None else R
    rows, notes = [], []
    reach = 3.0 * extent_kpc          # the cube (any orientation) plus a margin for the k-NN distances

    gas = snap.part(io.PT_GAS, ["Coordinates", "Masses", "Density"])
    if gas.get("count"):
        rel = io.periodic_delta(gas["Coordinates"], centre, snap.boxsize) * L
        hgas = gas_hsml_kpc(gas, u, a)
        near = np.linalg.norm(rel, axis=1) - hgas <= np.sqrt(3.0) * extent_kpc   # kernel reaches the cube
        rows.append(("gas", rel[near] @ R.T, gas["Masses"][near] * u.mass_to_msun, hgas[near]))
    else:
        notes.append("no gas")

    st = snap.part(io.PT_STAR, ["Coordinates", "Masses", "GFM_StellarFormationTime"])
    if st.get("count"):
        rel = io.periodic_delta(st["Coordinates"], centre, snap.boxsize) * L
        near = np.linalg.norm(rel, axis=1) <= reach
        if "GFM_StellarFormationTime" in st:
            near &= np.asarray(st["GFM_StellarFormationTime"], dtype=np.float64) > 0   # wind particles are not stars
        if near.sum() > STAR_KNN:
            rel = rel[near] @ R.T
            rows.append(("stars", rel, st["Masses"][near] * u.mass_to_msun, star_smoothing_kpc(rel)))
        else:
            notes.append("%d stars in the frame: stars row left out" % int(near.sum()))
    else:
        notes.append("no stars")

    dm = snap.part(io.PT_DM, ["Coordinates", "Masses"])
    if dm.get("count"):
        rel = io.periodic_delta(dm["Coordinates"], centre, snap.boxsize) * L
        near = np.linalg.norm(rel, axis=1) <= reach
        if near.sum() > STAR_KNN:
            rel = rel[near] @ R.T
            rows.append(("dark matter", rel, dm["Masses"][near] * u.mass_to_msun, star_smoothing_kpc(rel)))
        else:
            notes.append("%d DM particles in the frame: DM row left out" % int(near.sum()))
    else:
        notes.append("no high-resolution DM")
    return rows, notes


def plot_halo_components(snap, centre, outpath, extent_kpc=None, npix=400, title=None, axis=None, fallback_kpc=20.0):
    """Fig 26: gas, stars and dark matter (rows), face-on (left) and edge-on
    (right), in the galaxy's own spin frame (the same axis as fig 20).  The frame
    is halo-scale: HALO_VIEW_FRAC_R200 x R200c each side
    (:func:`halo_view_extent_kpc`), and the slab is as deep as it is wide.  Each
    row has its own colour map and shows four decades below its brightest
    pixels.  A row that cannot be made is left out and the title says why."""
    if extent_kpc is None:
        extent_kpc, scale = halo_view_extent_kpc(snap, fallback_kpc)
    else:
        scale = "%.3g kpc (set by hand)" % extent_kpc
    c = tuple(np.asarray(centre, dtype=np.float64).tolist())
    info = {"from": "given"}
    if axis is None:
        axis, info = _shared(snap, ("axis", c), lambda: galaxy_axis(snap, centre))
    R = rotation_to_axis(axis) if axis is not None else np.eye(3)
    frame = ("galaxy frame, spin from %s within %.3g kpc" % (info["from"], info.get("radius_kpc", np.nan))
             if axis is not None else "simulation frame (no galaxy spin found)")
    rows, notes = halo_view_rows(snap, centre, extent_kpc, R)
    if not rows:
        print("  [maps] gas / stars / DM view skipped: %s" % "; ".join(notes))
        return None

    bg, fg = "black", "white"
    unit, f = ("pc", 1e3) if extent_kpc < 1.0 else ("kpc", 1.0)
    per, area = (1e-6, "pc$^{-2}$") if unit == "pc" else (1.0, "kpc$^{-2}$")
    ext = (-f * extent_kpc, f * extent_kpc, -f * extent_kpc, f * extent_kpc)
    bar = scale_bar_length(2.0 * f * extent_kpc)
    style = {name: (cm, q) for name, cm, q in HALO_VIEW_ROWS}
    nrow = len(rows)
    fig, ax = plt.subplots(nrow, 2, figsize=(8.0, 4.0 * nrow + 0.7), squeeze=False, facecolor=bg,
                           gridspec_kw=dict(wspace=0.015, hspace=0.015, left=0.01, right=0.99, bottom=0.01,
                                            top=1.0 - 0.7 / (4.0 * nrow + 0.7)))
    for i, (name, rel, w, h) in enumerate(rows):
        cname, q = style[name]
        cmap = plt.get_cmap(cname).copy()
        cmap.set_bad(bg)
        cmap.set_under(bg)
        imgs = [project_adaptive(rel, w, h, extent_kpc, npix, depth_kpc=extent_kpc, plane=pl, normal=nm)[0] * per
                for pl, nm in (((0, 1), 2), ((0, 2), 1))]
        vmax = max(np.nanpercentile(im[im > 0], 99.9) if (im > 0).any() else 1.0 for im in imgs)
        norm = LogNorm(vmin=vmax * 1e-4, vmax=vmax)
        for j, (img, vname) in enumerate(zip(imgs, ("face-on", "edge-on"))):
            im = ax[i, j].imshow(np.where(img > 0, img, np.nan), origin="lower", extent=ext, norm=norm, cmap=cmap)
            dark_panel(ax[i, j], "%s, %s" % (name, vname), bar, unit, ext, spin_arrow=(j == 1 and axis is not None),
                       bg=bg, fg=fg)
        inset_colorbar(fig, ax[i, 0], im, r"%s [M$_\odot$ %s]" % (q, area), color=fg)
    head = "%s   z = %.2f   (%s)\nhalf-width %s%s" % (title or "", snap.z, frame, scale, "".join("\n" + n for n in notes))
    fig.suptitle(head, y=0.998, fontsize=8, color=fg, va="top")
    return savefig(fig, outpath, facecolor=bg)


def plot_halo_gas_properties(snap, centre, outpath, extent_kpc=None, npix=400, title=None, axis=None,
                             fallback_kpc=20.0):
    """Fig 28: the gas of fig 26's frame (same axis, same 0.15 R200c
    half-width), face-on (left) and edge-on (right).  Rows: mass-weighted
    temperature, star-formation-rate surface density, mass-weighted gas
    metallicity in units of the build's solar value
    (:func:`metallicity.solar_z`).  Each cell is spread over its own size, as in
    fig 26; a pixel no cell reaches is black.  Temperature and metallicity use
    the 0.5-99.9 percentile range of the two views; SFR shows four decades
    below its brightest pixels.  A row whose field is not in the snapshot is
    left out and the title says why."""
    from .metallicity import solar_z

    if extent_kpc is None:
        extent_kpc, scale = halo_view_extent_kpc(snap, fallback_kpc)
    else:
        scale = "%.3g kpc (set by hand)" % extent_kpc
    c = tuple(np.asarray(centre, dtype=np.float64).tolist())
    info = {"from": "given"}
    if axis is None:
        axis, info = _shared(snap, ("axis", c), lambda: galaxy_axis(snap, centre))
    R = rotation_to_axis(axis) if axis is not None else np.eye(3)
    frame = ("galaxy frame, spin from %s within %.3g kpc" % (info["from"], info.get("radius_kpc", np.nan))
             if axis is not None else "simulation frame (no galaxy spin found)")

    u, a = snap.units, snap.a
    gas = snap.part(io.PT_GAS, ["Coordinates", "Masses", "Density", "InternalEnergy", "ElectronAbundance",
                                "StarFormationRate", "GFM_Metallicity"])
    if not gas.get("count"):
        print("  [maps] temperature / SFR / metallicity view skipped: no gas")
        return None
    rel = io.periodic_delta(gas["Coordinates"], centre, snap.boxsize) * u.length_to_kpc(a)
    hgas = gas_hsml_kpc(gas, u, a)
    near = np.linalg.norm(rel, axis=1) - hgas <= np.sqrt(3.0) * extent_kpc      # kernel reaches the cube
    rel, h, m = rel[near] @ R.T, hgas[near], gas["Masses"][near] * u.mass_to_msun

    unit, f = ("pc", 1e3) if extent_kpc < 1.0 else ("kpc", 1.0)
    per, area = (1e-6, "pc$^{-2}$") if unit == "pc" else (1.0, "kpc$^{-2}$")
    # rows: (label, weights, values or None for a surface density, colour map, colour-bar label, how scaled)
    rows, notes = [], []
    if "InternalEnergy" in gas:
        T = u.temperature(gas["InternalEnergy"][near], gas["ElectronAbundance"][near] if "ElectronAbundance" in gas
                          else None)
        rows.append(("temperature", m, T, "inferno", "mass-weighted $T$ [K]", "range"))
    else:
        notes.append("no InternalEnergy: temperature row left out")
    if "StarFormationRate" in gas:
        sfr = np.asarray(gas["StarFormationRate"][near], dtype=np.float64)   # AREPO writes Msun/yr
        if (sfr > 0).any():
            rows.append(("star formation", sfr, None, "magma",
                         r"$\Sigma_{\rm SFR}$ [M$_\odot$ yr$^{-1}$ %s]" % area, "decades"))
        else:
            notes.append("no star-forming gas in the frame: SFR row left out")
    else:
        notes.append("no StarFormationRate: SFR row left out")
    if "GFM_Metallicity" in gas:
        zsun = solar_z(snap)
        rows.append(("metallicity", m, np.asarray(gas["GFM_Metallicity"][near], dtype=np.float64) / zsun, "viridis",
                     r"mass-weighted $Z_{\rm gas}/Z_\odot$ ($Z_\odot$ = %g)" % zsun, "range"))
    else:
        notes.append("no GFM_Metallicity: metallicity row left out")
    if not rows:
        print("  [maps] temperature / SFR / metallicity view skipped: %s" % "; ".join(notes))
        return None

    bg, fg = "black", "white"
    ext = (-f * extent_kpc, f * extent_kpc, -f * extent_kpc, f * extent_kpc)
    bar = scale_bar_length(2.0 * f * extent_kpc)
    nrow = len(rows)
    fig, ax = plt.subplots(nrow, 2, figsize=(8.0, 4.0 * nrow + 0.7), squeeze=False, facecolor=bg,
                           gridspec_kw=dict(wspace=0.015, hspace=0.015, left=0.01, right=0.99, bottom=0.01,
                                            top=1.0 - 0.7 / (4.0 * nrow + 0.7)))
    for i, (name, w, vals, cname, cbl, how) in enumerate(rows):
        cmap = plt.get_cmap(cname).copy()
        cmap.set_bad(bg)
        cmap.set_under(bg)
        imgs = [project_adaptive(rel, w, h, extent_kpc, npix, depth_kpc=extent_kpc, plane=pl, normal=nm,
                                 values=vals)[0] for pl, nm in (((0, 1), 2), ((0, 2), 1))]
        if vals is None:
            imgs = [im * per for im in imgs]
        good = np.concatenate([im[np.isfinite(im) & (im > 0)] for im in imgs])
        if good.size == 0:
            vmin, vmax = 1.0, 10.0
        elif how == "decades":
            vmax = np.percentile(good, 99.9)
            vmin = vmax * 1e-4
        else:
            vmin, vmax = np.percentile(good, 0.5), np.percentile(good, 99.9)
            if vmax < 100.0 * vmin:                # at least two decades, so the log colour bar has major ticks
                mid = np.sqrt(vmin * vmax)
                vmin, vmax = mid / 10.0, mid * 10.0
        norm = LogNorm(vmin=vmin, vmax=max(vmax, vmin * 1.0001))
        for j, (img, vname) in enumerate(zip(imgs, ("face-on", "edge-on"))):
            im = ax[i, j].imshow(np.where(np.isfinite(img) & (img > 0), img, np.nan), origin="lower", extent=ext,
                                 norm=norm, cmap=cmap)
            dark_panel(ax[i, j], "%s, %s" % (name, vname), bar, unit, ext, spin_arrow=(j == 1 and axis is not None),
                       bg=bg, fg=fg)
        inset_colorbar(fig, ax[i, 0], im, cbl, color=fg)
    head = "%s   z = %.2f   (%s)\ngas only; half-width %s%s" % (title or "", snap.z, frame, scale,
                                                               "".join("\n" + n for n in notes))
    fig.suptitle(head, y=0.998, fontsize=8, color=fg, va="top")
    return savefig(fig, outpath, facecolor=bg)


def scale_bar_length(width):
    """A round bar length (1, 2 or 5 x 10^n) of at most a quarter of ``width``."""
    if not width > 0:
        return 1.0
    top = 0.25 * width
    p = 10.0 ** np.floor(np.log10(top))
    return max(m * p for m in (1.0, 2.0, 5.0) if m * p <= top)


def draw_scale_bar(ax, length, unit, extent, color="white"):
    """Horizontal bar of ``length`` (data units) in the lower-left corner, labelled above."""
    x0 = extent[0] + 0.06 * (extent[1] - extent[0])
    y0 = extent[2] + 0.07 * (extent[3] - extent[2])
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=2.0, solid_capstyle="butt")
    ax.text(x0 + 0.5 * length, y0 + 0.02 * (extent[3] - extent[2]), "%g %s" % (length, unit),
            color=color, ha="center", va="bottom", fontsize=9)


def inset_colorbar(fig, ax, im, label, color="white", bounds=(0.05, 0.89, 0.45, 0.028)):
    """Horizontal colour bar inside ``ax`` (default top left; ``bounds`` in axes
    fraction), label and ticks above it."""
    cax = ax.inset_axes(list(bounds))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(label, color=color, fontsize=8, labelpad=2)
    cax.xaxis.set_label_position("top")
    cax.xaxis.set_ticks_position("top")
    cax.tick_params(colors=color, labelsize=7, which="both")
    cb.outline.set_edgecolor(color)
    return cb


def plot_projection_grid(snap, centre, outpath, extent_kpc=20.0, npix=400, axis=None, title=None, depth_kpc=None):
    """Six-panel view of the gas around the black hole.

    Top row: face-on (looking down the jet axis) column density, temperature,
    radial velocity.  Bottom row: the same, edge-on.  With ``axis=None`` the
    simulation's own xyz frame is used instead.
    """
    u = snap.units
    L = u.length_to_kpc(snap.a)
    gas = snap.part(io.PT_GAS, ["Coordinates", "Masses", "Velocities", "Density", "InternalEnergy", "ElectronAbundance"])
    if gas.get("count", 0) == 0:
        return None

    rel = io.periodic_delta(gas["Coordinates"], centre, snap.boxsize) * L
    r = np.linalg.norm(rel, axis=1)
    hgas = gas_hsml_kpc(gas, u, snap.a)
    inner = r <= extent_kpc * 2.0
    near = r - hgas <= extent_kpc * 2.0          # every cell whose kernel reaches the 2 x extent sphere
    vc = np.average(gas["Velocities"][inner], axis=0, weights=gas["Masses"][inner])
    rel, hgas = rel[near], hgas[near]
    m = gas["Masses"][near] * u.mass_to_msun
    T = u.temperature(gas["InternalEnergy"][near], gas["ElectronAbundance"][near] if "ElectronAbundance" in gas else None)

    # peculiar velocity plus the Hubble flow H(a) r (rel is in physical kpc)
    dv = (gas["Velocities"][near] - vc) * u.peculiar_velocity_to_kms(snap.a) + u.hubble_kms_per_kpc(snap.a) * rel
    with np.errstate(invalid="ignore", divide="ignore"):
        vr = np.sum(rel * dv, axis=1) / np.maximum(np.linalg.norm(rel, axis=1), 1e-6)

    if axis is not None:
        R = rotation_to_axis(axis)
        rel = rel @ R.T
        dv = dv @ R.T
        frame = "jet frame"
    else:
        frame = "simulation frame"

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 8.6))

    views = [
        ("face-on (looking down the axis)", (0, 1), 2),
        ("edge-on", (0, 2), 1),
    ]

    for row, (vname, plane, normal) in enumerate(views):
        img, ext = project_adaptive(rel, m, hgas, extent_kpc, npix, depth_kpc, plane, normal)
        a = ax[row, 0]
        finite = img[np.isfinite(img) & (img > 0)]
        vmin = np.percentile(finite, 5) if finite.size else 1.0
        vmax = np.percentile(finite, 99.9) if finite.size else 10.0
        im = a.imshow(img, origin="lower", extent=ext, norm=LogNorm(vmin=max(vmin, vmax * 1e-6), vmax=vmax), cmap="magma")
        fig.colorbar(im, ax=a, label=r"$\Sigma_{\rm gas}$ [M$_\odot$ kpc$^{-2}$]")
        label_panel(a, "column density", color="w", stroke=True)

        img, ext = project_adaptive(rel, m, hgas, extent_kpc, npix, depth_kpc, plane, normal,
                                    values=np.log10(np.maximum(T, 1.0)))
        a = ax[row, 1]
        im = a.imshow(img, origin="lower", extent=ext, cmap="inferno", vmin=3.0, vmax=7.5)
        fig.colorbar(im, ax=a, label=r"$\langle\log_{10}T\rangle$ [K]")
        label_panel(a, "temperature", color="w", stroke=True)

        img, ext = project_adaptive(rel, m, hgas, extent_kpc, npix, depth_kpc, plane, normal, values=vr)
        a = ax[row, 2]
        lim = np.nanpercentile(np.abs(img), 98) if np.isfinite(img).any() else 100.0
        im = a.imshow(img, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        fig.colorbar(im, ax=a, label=r"$\langle v_r\rangle$ [km s$^{-1}$]")
        label_panel(a, "radial velocity", color="k", stroke=True)

    # Row identity (face-on / edge-on) goes on the leftmost y-axis label
    # instead of prefixing every one of the three panel titles -- at fontsize
    # 9 the full "face-on (looking down the axis): column density" string ran
    # past the right edge of a ~4.5in-wide panel.
    for row, (vname, _, _) in enumerate(views):
        ax[row, 0].set_ylabel("%s\nkpc" % vname, fontsize=8)
    for a in ax.ravel():
        a.set_xlabel("kpc")
        if not a.get_ylabel():
            a.set_ylabel("kpc")
        a.plot(0, 0, "+", color="w", ms=8, mew=1.2)

    fig.suptitle("%s   z = %.2f   (%s)" % (title or "", snap.z, frame), y=0.995)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_phase_diagram(snap, centre=None, outpath=None, radius_kpc=None, title=None):
    """Density-temperature phase diagram, mass-weighted.

    The equation-of-state branch (a tight power law at high density) is the
    SMUGGLE/GFM effective EoS, not real thermodynamics -- see the note in
    :func:`galaxy.gas_phase_masks`.  A feedback model that works shows a
    populated hot, low-density branch that is *absent* from a no-feedback run.
    """
    u = snap.units
    gas = snap.part(io.PT_GAS, ["Coordinates", "Masses", "Density", "InternalEnergy", "ElectronAbundance", "StarFormationRate"])
    if gas.get("count", 0) == 0:
        return None

    sel = np.ones(gas["Masses"].shape, dtype=bool)
    if centre is not None and radius_kpc:
        r = io.radius_from(gas["Coordinates"], centre, snap.boxsize) * u.length_to_kpc(snap.a)
        sel = r <= radius_kpc

    nH = gas["Density"][sel] * u.density_to_nH_cgs(snap.a)
    T = u.temperature(gas["InternalEnergy"][sel], gas["ElectronAbundance"][sel] if "ElectronAbundance" in gas else None)
    m = gas["Masses"][sel] * u.mass_to_msun
    good = (nH > 0) & (T > 0)

    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.2))

    a = ax[0]
    h = a.hexbin(np.log10(nH[good]), np.log10(T[good]), C=m[good], reduce_C_function=np.sum, bins="log", gridsize=70, cmap="magma")
    fig.colorbar(h, ax=a, label=r"$\log_{10}$ mass [M$_\odot$]")
    from .galaxy import NH_DENSE, T_COLD, T_WARM

    a.axhline(np.log10(T_COLD), color="w", ls="--", lw=0.8)
    a.axhline(np.log10(T_WARM), color="w", ls=":", lw=0.8)
    a.axvline(np.log10(NH_DENSE), color="w", ls="-.", lw=0.8)
    a.set_xlabel(r"$\log_{10} n_{\rm H}$ [cm$^{-3}$]")
    a.set_ylabel(r"$\log_{10} T$ [K]")
    label_panel(a, "(a) phase diagram", color="w", stroke=True)

    a = ax[1]
    if "StarFormationRate" in gas:
        sf = gas["StarFormationRate"][sel][good]
        m2 = sf > 0
        if m2.any():
            a.hexbin(np.log10(nH[good][m2]), np.log10(T[good][m2]), C=sf[m2], reduce_C_function=np.sum, bins="log", gridsize=60, cmap="viridis")
            a.set_xlabel(r"$\log_{10} n_{\rm H}$ [cm$^{-3}$]")
            a.set_ylabel(r"$\log_{10} T$ [K]")
            label_panel(a, "(b) star-forming cells", color="w", stroke=True)
        else:
            a.text(0.5, 0.5, "no star-forming cells\nin the aperture", ha="center", va="center", transform=a.transAxes)
    fig.suptitle("%s   z = %.2f" % (title or "", snap.z), y=1.0)
    fig.tight_layout()
    return savefig(fig, outpath)


def softening_kpc(snap, parttypes=(1, 4)):
    """Largest Plummer-equivalent gravitational softening (physical kpc) among
    ``parttypes`` (default DM and stars), from the snapshot's /Parameters:
    eps = min(SofteningComovingType_k * a, SofteningMaxPhysType_k) with
    k = SofteningTypeOfPartType_i.  None if the parameters are not there."""
    p = getattr(snap, "parameters", None) or {}
    eps = []
    for i in parttypes:
        k = p.get("SofteningTypeOfPartType%d" % i)
        if k is None:
            continue
        k = int(k)
        com = p.get("SofteningComovingType%d" % k)
        if com is None:
            continue
        e = float(com) * snap.a
        mx = p.get("SofteningMaxPhysType%d" % k)
        if mx is not None and float(mx) > 0:
            e = min(e, float(mx))
        eps.append(e * snap.units.length_to_kpc(1.0))   # physical code length -> kpc
    return max(eps) if eps else None


def plot_radial_profiles(snap, centre, outpath, rmax_kpc=50.0, title=None):
    """Radial profiles of density, temperature, radial velocity and enclosed mass."""
    from . import galaxy

    fig, ax = plt.subplots(2, 2, figsize=(10.0, 7.0))
    bins = np.logspace(-1.5, np.log10(rmax_kpc), 40)

    p = galaxy.radial_profile(snap, centre, io.PT_GAS, "density", bins=bins)
    ax[0, 0].plot(p["r"], p["value"], color=C["gas"], label="all gas")
    for ph, col in (("cold", C["gas_cold"]), ("hot", C["gas_hot"])):
        q = galaxy.radial_profile(snap, centre, io.PT_GAS, "density", bins=bins, phase=ph)
        ax[0, 0].plot(q["r"], q["value"], color=col, ls="--", lw=1.0, label=ph)
    ax[0, 0].set_xscale("log")
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_ylabel(r"$n_{\rm H}$ [cm$^{-3}$]")
    ax[0, 0].legend(fontsize=7)
    label_panel(ax[0, 0], "(a) gas density")

    p = galaxy.radial_profile(snap, centre, io.PT_GAS, "temp", bins=bins)
    ax[0, 1].plot(p["r"], p["value"], color=C["gas_hot"])
    ax[0, 1].set_xscale("log")
    ax[0, 1].set_yscale("log")
    ax[0, 1].set_ylabel(r"$T$ [K]")
    label_panel(ax[0, 1], "(b) temperature")

    p = galaxy.radial_profile(snap, centre, io.PT_GAS, "vrad", bins=bins)
    ax[1, 0].plot(p["r"], p["value"], color=PALETTE["blue"])
    ax[1, 0].axhline(0, color=PALETTE["grey"], lw=0.8)
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_ylabel(r"$v_r$ [km s$^{-1}$]  (+ = outflow)")
    ax[1, 0].set_xlabel("r [kpc]")
    label_panel(ax[1, 0], "(c) radial velocity")

    # A rotation curve is read on a linear radius axis: the flat part and the
    # DM contribution live at 5-50 kpc, and on a log axis half the panel would
    # be the unresolved centre.
    rc = galaxy.rotation_curve(snap, centre, rmax_kpc=rmax_kpc, nbins=120, log=False)
    # The BH is plotted too: it dominates inside its sphere of influence, and
    # seeing where that is makes the inner rotation curve interpretable.
    for k, col in (("total", PALETTE["black"]), ("dm", C["dm"]), ("stars", C["stars"]), ("gas", C["gas"]), ("bh", C["bh"])):
        ax[1, 1].plot(rc["r"], rc[k], color=col, label=k, lw=1.4 if k == "total" else 1.0, ls="-" if k != "bh" else ":")
    ax[1, 1].set_ylabel(r"$v_{\rm circ}$ [km s$^{-1}$]")
    ax[1, 1].set_xlabel("r [kpc]")
    ax[1, 1].legend(fontsize=7)
    label_panel(ax[1, 1], "(d) circular velocity")

    for a in ax.ravel():
        a.set_xlim(bins[0], bins[-1])
    ax[1, 1].set_xlim(0.0, rmax_kpc)
    eps = softening_kpc(snap)
    if eps:
        # inside ~2.8 eps (the spline softening length) gravity is softened:
        # the curve there says nothing about the mass distribution
        ax[1, 1].axvspan(0.0, 2.8 * eps, color=PALETTE["grey"], alpha=0.25, lw=0,
                         label=r"$< 2.8\,\epsilon$ (%.2g kpc), unresolved" % (2.8 * eps))
        ax[1, 1].legend(fontsize=7)
    fig.suptitle("%s   z = %.2f" % (title or "", snap.z), y=0.99)
    fig.tight_layout()
    return savefig(fig, outpath)


# ---------------------------------------------------------------------------
# Fig 30: the BH journey -- where the main BH's lineage sits, snapshot by snapshot
# ---------------------------------------------------------------------------

JOURNEY_HALF_KPC = 12.0      # frame half-width (physical kpc): 24 kpc wide, slab as deep
JOURNEY_NPANEL = 9           # 3 x 3 snapshots
JOURNEY_C_RADIUS_KPC = 2.0   # C = stars within this of the final BH at the last snapshot
JOURNEY_C_MIN_STARS = 20


def journey_snapshots(output_dir, first_num=None, n=JOURNEY_NPANEL):
    """``n`` snapshots evenly spaced from ``first_num`` (default: the first
    snapshot) to the last, the last always included."""
    nums = np.asarray(io.available_snapshots(output_dir))
    if first_num is not None:
        nums = nums[nums >= first_num]
    if len(nums) <= n:
        return [int(x) for x in nums]
    idx = np.unique(np.round(np.linspace(0, len(nums) - 1, n)).astype(int))
    return [int(nums[i]) for i in idx]


def _journey_frame_snap(output_dir, num, units, track, lineage_ids, c_ids):
    """Everything fig 30 needs from one snapshot, in physical kpc relative to A."""
    from . import catalog as catalog_mod
    snap = io.Snapshot(output_dir, num, units=units)
    u, a = snap.units, snap.a
    L = u.length_to_kpc(a)
    out = {"num": num, "z": snap.z, "notes": []}

    # A: the tracked galaxy (DM core of coretrack), else the catalogue's target galaxy
    cat, sub_a = None, None
    try:
        cat = catalog_mod.load(snap)
    except Exception:
        cat = None
    if track is not None and num in track:
        sub_a, cen_a = track[num]
        out["a_from"] = "core track"
    elif cat is not None and cat.n_sub:
        sub_a = cat.target_index()
        cen_a = np.asarray(cat.s("pos"))[sub_a]
        out["a_from"] = "catalogue target"
    else:
        return None
    cen_a = np.asarray(cen_a, dtype=np.float64)
    rel = lambda p: io.periodic_delta(np.atleast_2d(p), cen_a, snap.boxsize) * L

    # group centre and B (the group's central, when it is not A itself)
    out["group"] = out["b"] = None
    if cat is not None and cat.n_sub and sub_a is not None and 0 <= int(sub_a) < cat.n_sub:
        gn = cat.group_of()
        first = cat.g("firstsub")
        if gn is not None:
            g = int(gn[int(sub_a)])
            gpos = cat.g("pos")
            if gpos is not None:
                out["group"] = rel(np.asarray(gpos)[g])[0]
            if first is not None and int(first[g]) >= 0 and int(first[g]) != int(sub_a):
                out["b"] = rel(np.asarray(cat.s("pos"))[int(first[g])])[0]

    # stars: the map, and C (the final BH's host stars, found again by ID)
    st = snap.part(io.PT_STAR, ["Coordinates", "Masses", "ParticleIDs", "GFM_StellarFormationTime"], cache=False)
    out["stars"] = None
    out["c"] = None
    if st.get("count"):
        r = rel(st["Coordinates"])
        ok = np.ones(len(r), dtype=bool)
        if "GFM_StellarFormationTime" in st:
            ok = np.asarray(st["GFM_StellarFormationTime"], dtype=np.float64) > 0
        near = ok & (np.max(np.abs(r), axis=1) <= 2.0 * JOURNEY_HALF_KPC)
        if near.sum() > STAR_KNN:
            out["stars"] = (r[near], st["Masses"][near] * u.mass_to_msun, star_smoothing_kpc(r[near]))
        if c_ids is not None and "ParticleIDs" in st:
            m = ok & np.isin(st["ParticleIDs"], c_ids)
            if m.sum() >= JOURNEY_C_MIN_STARS:
                from .galaxy import shrinking_sphere
                rc, mc = r[m], np.asarray(st["Masses"][m], dtype=np.float64)
                c0 = np.median(rc, axis=0)
                out["c"] = shrinking_sphere(rc, mc, c0, np.max(np.linalg.norm(rc - c0, axis=1)),
                                            min_particles=JOURNEY_C_MIN_STARS)
                out["c_nstar"] = int(m.sum())
    else:
        out["notes"].append("no stars")

    # BHs: the lineage BH (most massive progenitor of the final BH present), the rest
    bh = snap.part(io.PT_BH, ["Coordinates", "ParticleIDs", "BH_Mass"], cache=False)
    out["lineage"], out["others"] = None, np.zeros((0, 3))
    if bh.get("count") and "ParticleIDs" in bh:
        r = rel(bh["Coordinates"])
        ids = np.asarray(bh["ParticleIDs"]).astype(np.int64)
        mb = np.asarray(bh["BH_Mass"], dtype=np.float64) * u.mass_to_msun
        isl = np.isin(ids, np.fromiter(lineage_ids, dtype=np.int64)) if lineage_ids else np.zeros(len(ids), bool)
        k = None
        if isl.any():
            k = int(np.flatnonzero(isl)[np.argmax(mb[isl])])
            out["lineage"] = (int(ids[k]), float(mb[k]), r[k])
        rest = np.ones(len(ids), dtype=bool)
        if k is not None:
            rest[k] = False
        out["others"] = r[rest]
        out["n_bh_frame"] = int(np.sum(np.max(np.abs(r), axis=1) <= JOURNEY_HALF_KPC))
    return out


def plot_bh_journey(output_dir, units, outpath, final_id, mergers=None, track=None, title=None, npix=300):
    """Fig 30: where the main BH's lineage sits, at up to JOURNEY_NPANEL snapshots
    from the first one holding a progenitor to the last.  Each panel is the
    stellar surface density (x-y, simulation axes, slab as deep as wide),
    JOURNEY_HALF_KPC each side of galaxy A, with:

    * A -- the target galaxy (the coretrack DM core; else the catalogue target);
    * red star -- the lineage BH: the most massive BH present that is the final
      BH or one of its progenitors (:func:`bh_logs.progenitor_tree`), so its ID
      changes where a more massive progenitor merged in;
    * C (open circle) -- the galaxy hosting the final BH at the last snapshot,
      found again at each snapshot as the shrinking-sphere centre of those of
      its stars (within JOURNEY_C_RADIUS_KPC of the BH) that exist already;
    * B (cyan cross) -- the central galaxy of A's FoF group, when that is not A;
    * small diamonds -- every other BH.

    The header of each panel gives the lineage BH's ID, mass and distance from A,
    from C and from the group centre (GroupPos); markers outside the frame are
    listed in the lower right with their distance."""
    from . import bh_logs
    if final_id is None:
        print("  [maps] BH journey skipped: no final BH (no BH in the last snapshot)")
        return None
    lineage_ids = {int(final_id)}
    if mergers is not None and len(mergers.get("time", [])):
        _, ids = bh_logs.progenitor_tree(mergers, int(final_id))
        lineage_ids |= {int(i) for i in ids}

    nums_all = io.available_snapshots(output_dir)
    if not nums_all:
        return None
    last = io.Snapshot(output_dir, nums_all[-1], units=units)
    L = last.units.length_to_kpc(last.a)
    bh = last.part(io.PT_BH, ["Coordinates", "ParticleIDs"], cache=False)
    c_ids = None
    if bh.get("count") and "ParticleIDs" in bh:
        k = np.flatnonzero(np.asarray(bh["ParticleIDs"]).astype(np.int64) == int(final_id))
        st = last.part(io.PT_STAR, ["Coordinates", "ParticleIDs"], cache=False)
        if len(k) and st.get("count") and "ParticleIDs" in st:
            d = io.radius_from(st["Coordinates"], bh["Coordinates"][k[0]], last.boxsize) * L
            c_ids = np.asarray(st["ParticleIDs"])[d <= JOURNEY_C_RADIUS_KPC]
            if c_ids.size < JOURNEY_C_MIN_STARS:
                c_ids = None

    # first snapshot that holds a progenitor
    first = None
    for n in nums_all:
        b = io.Snapshot(output_dir, n, units=units).part(io.PT_BH, ["ParticleIDs"], cache=False)
        if b.get("count") and "ParticleIDs" in b and np.isin(np.asarray(b["ParticleIDs"]).astype(np.int64),
                                                              list(lineage_ids)).any():
            first = n
            break
    if first is None:
        print("  [maps] BH journey skipped: BH %d and its progenitors are in no snapshot" % final_id)
        return None
    frames = [f for f in (_journey_frame_snap(output_dir, n, units, track, lineage_ids, c_ids)
                          for n in journey_snapshots(output_dir, first)) if f is not None]
    if not frames:
        return None

    H = JOURNEY_HALF_KPC
    ext = (-H, H, -H, H)
    imgs = []
    for f in frames:
        if f["stars"] is None:
            imgs.append(None)
            continue
        rr, w, h = f["stars"]
        imgs.append(project_adaptive(rr, w, h, H, npix, depth_kpc=H, plane=(0, 1), normal=2)[0] * 1e-6)
    good = [im[im > 0] for im in imgs if im is not None and (im > 0).any()]
    vmax = max(np.nanpercentile(g, 99.9) for g in good) if good else 1.0
    norm = LogNorm(vmin=vmax * 1e-4, vmax=vmax)
    cmap = plt.get_cmap("bone").copy()
    cmap.set_bad("black")
    cmap.set_under("black")

    ncol = 3
    nrow = int(np.ceil(len(frames) / ncol))
    figh = 3.6 * nrow + 0.9
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, figh), squeeze=False, facecolor="black",
                           gridspec_kw=dict(wspace=0.02, hspace=0.02, left=0.01, right=0.99, bottom=0.01,
                                            top=1.0 - 0.9 / figh))
    bar = scale_bar_length(2.0 * H)
    inside = lambda p: p is not None and abs(p[0]) <= H and abs(p[1]) <= H
    dist = lambda p, q: (np.linalg.norm(np.asarray(p) - np.asarray(q)) if p is not None and q is not None else np.nan)
    from matplotlib import patheffects
    stroke = [patheffects.withStroke(linewidth=2.0, foreground="black")]
    im = None
    for i, a_ in enumerate(ax.flat):
        a_.set_facecolor("black")
        a_.set_xticks([])
        a_.set_yticks([])
        if i >= len(frames):
            a_.axis("off")
            continue
        f = frames[i]
        if imgs[i] is not None:
            im = a_.imshow(np.where(imgs[i] > 0, imgs[i], np.nan), origin="lower", extent=ext, norm=norm, cmap=cmap)
        a_.set_xlim(-H, H)
        a_.set_ylim(-H, H)
        draw_scale_bar(a_, bar, "kpc", ext)
        o = f["others"]
        if len(o):
            m = (np.abs(o[:, 0]) <= H) & (np.abs(o[:, 1]) <= H) & (np.abs(o[:, 2]) <= H)
            a_.scatter(o[m, 0], o[m, 1], marker="D", s=14, facecolor=PALETTE["yellow"], edgecolor="k", lw=0.4,
                       zorder=5)
        a_.annotate("A", (0, 0), xytext=(6, 5), textcoords="offset points", color="white", fontsize=9,
                    fontweight="bold", path_effects=stroke)
        a_.scatter([0], [0], marker="o", s=60, facecolor="none", edgecolor="white", lw=1.0, zorder=6)
        off = []
        if f["b"] is not None:
            if inside(f["b"]):
                a_.scatter([f["b"][0]], [f["b"][1]], marker="+", s=160, color=PALETTE["skyblue"], lw=1.6, zorder=6)
                a_.annotate("B", f["b"][:2], xytext=(-10, 4), textcoords="offset points", color=PALETTE["skyblue"],
                            fontsize=9, fontweight="bold", path_effects=stroke)
            else:
                off.append(("B (group central)", np.linalg.norm(f["b"]), PALETTE["skyblue"]))
        if f["c"] is not None:
            if inside(f["c"]):
                a_.scatter([f["c"][0]], [f["c"][1]], marker="o", s=90, facecolor="none", edgecolor=PALETTE["orange"],
                           lw=1.2, zorder=6)
                a_.annotate("C", f["c"][:2], xytext=(6, -10), textcoords="offset points", color=PALETTE["orange"],
                            fontsize=9, fontweight="bold", path_effects=stroke)
            else:
                off.append(("C", np.linalg.norm(f["c"]), PALETTE["orange"]))
        if f["group"] is not None and not inside(f["group"]):
            off.append(("group centre", np.linalg.norm(f["group"]), PALETTE["skyblue"]))
        nb = f.get("n_bh_frame", 0)
        head = "snap %d, z = %.2f, %d BH%s in frame" % (f["num"], f["z"], nb, "" if nb == 1 else "s")
        if f["lineage"] is not None:
            bid, bm, bp = f["lineage"]
            if inside(bp):
                a_.scatter([bp[0]], [bp[1]], marker="*", s=130, color="red", edgecolor="white", lw=0.6, zorder=7)
            else:
                off.append(("lineage BH", np.linalg.norm(bp), "red"))
            head += "\nlineage BH %d: %.3g M$_\\odot$" % (bid, bm)
            head += "\n%.2f kpc from A" % np.linalg.norm(bp)
            if f["c"] is not None:
                head += ", %.2f from C" % dist(bp, f["c"])
            if f["group"] is not None:
                head += ", %.2f from group centre" % dist(bp, f["group"])
        else:
            head += "\nno progenitor of BH %d yet" % final_id
        a_.text(0.02, 0.98, head, transform=a_.transAxes, color="white", fontsize=6, va="top")
        for j, (name, d, col) in enumerate(off):
            a_.text(0.98, 0.03 + 0.05 * j, "%s: off panel, %.0f kpc" % (name, d), transform=a_.transAxes,
                    color=col, fontsize=5.5, ha="right")
    if im is not None:   # colour bar in the title strip, right
        cax = fig.add_axes([0.76, 1.0 - 0.55 / figh, 0.22, 0.12 / figh])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label(r"$\Sigma_\star$ [M$_\odot$ pc$^{-2}$]", color="white", fontsize=7, labelpad=1)
        cax.xaxis.set_label_position("top")
        cax.tick_params(colors="white", labelsize=6, which="both")
        cb.outline.set_edgecolor("white")
    cnote = ("C = stars within %g kpc of BH %d at snap %d, found again by ID" % (JOURNEY_C_RADIUS_KPC, final_id,
             nums_all[-1]) if c_ids is not None else "C not drawn (fewer than %d stars near the final BH)"
             % JOURNEY_C_MIN_STARS)
    fig.text(0.01, 1.0 - 0.08 / figh,
             "%s  stellar surface density (x-y, depth = width), %g kpc wide, centred on galaxy A (%s)\n"
             "red star = lineage BH (most massive progenitor of BH %d present; %d IDs in its tree); "
             "diamonds = other BHs\n%s; B = central of A's FoF group"
             % (title or "", 2 * H, frames[-1].get("a_from", "?"), final_id, len(lineage_ids), cnote),
             fontsize=7, color="white", va="top", ha="left")
    return savefig(fig, outpath, facecolor="black")
