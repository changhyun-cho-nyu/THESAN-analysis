"""
Scaling relations, compared against observational and semi-empirical constraints.

Two complementary views:

  * the **evolutionary track** of the central galaxy through each plane, from
    the snapshot history -- this is what tells you whether the model gets to
    the right place and by what route;
  * the **population** of resolved subhaloes in a single snapshot -- for a zoom
    this is only the handful of objects in the high-resolution region, so treat
    it as a sanity check rather than a statistical statement.

A resolution caveat that applies to all of them: a subhalo with fewer than
~100 star particles has a stellar mass that is dominated by Poisson noise and a
velocity dispersion that is meaningless.  :func:`population_from_catalog`
enforces a particle-count floor rather than a mass floor, so the cut follows
the actual resolution of the run.
"""

from __future__ import annotations

import numpy as np

from . import arepo_io as io
from . import catalog, history, obs
from .plotstyle import COMPONENT_COLORS as C
from .plotstyle import PALETTE, label_panel, plt, running_percentiles, savefig, shade_band

# ---------------------------------------------------------------------------
# Extracting a population from the Subfind catalogue
# ---------------------------------------------------------------------------

def most_massive_bh(snap, cat):
    """``(M_BH, note)``: BH_Mass [Msun] of the most massive single BH of every subhalo, NaN where it has none.

    ``SubhaloBHMass`` is the *sum* over a subhalo's BHs, which is far above any
    single BH when a galaxy holds many (stellar-remnant seeds).  The BHs are
    the subhalo's slice of PartType5 (``SubhaloOffsetType`` / ``SubhaloLenType``);
    a slice whose sum does not match ``SubhaloBHMass`` to 1 % does not hold this
    subhalo's BHs, and that subhalo is NaN.  ``(None, reason)`` if the maximum
    cannot be found at all.
    """
    lt, ot, total = cat.s("lentype"), cat.s("offsettype"), cat.s("bhmass")
    if lt is None or ot is None or total is None:
        return None, "catalogue has no SubhaloLenType, SubhaloOffsetType or SubhaloBHMass"
    bh = snap.part(io.PT_BH, ["BH_Mass"])
    if not bh.get("count") or "BH_Mass" not in bh:
        return None, "no BH_Mass in the snapshot"
    mass = np.asarray(bh["BH_Mass"], dtype=np.float64)
    lt, ot = np.asarray(lt, dtype=np.int64)[:, io.PT_BH], np.asarray(ot, dtype=np.int64)[:, io.PT_BH]
    total = np.asarray(total, dtype=np.float64)
    out = np.full(lt.size, np.nan)
    with_bh = np.nonzero(lt > 0)[0]
    for i in with_bh:
        m = mass[ot[i]:ot[i] + lt[i]]
        if m.size == lt[i] and abs(m.sum() - total[i]) <= 0.01 * total[i]:
            out[i] = m.max()
    bad = int(np.isnan(out[with_bh]).sum())
    if with_bh.size and bad == with_bh.size:
        return None, "the snapshot's BHs are not in subhalo order"
    return out * snap.units.mass_to_msun, ("%d of %d subhaloes with BHs left out: BH slice does not match SubhaloBHMass"
                                           % (bad, with_bh.size) if bad else "")


def population_from_catalog(snap, min_star_particles=10, use_inrad=True, centrals_only=False,
                            min_highres=None, cat=None):
    """Physical-unit table of *individual galaxies* from one snapshot.

    Every number here is a Subhalo property.  For a THESAN-Zoom run the FoF
    Group is the whole zoom system -- the main halo and all its satellites
    together -- so a Group-level stellar mass is the sum over several galaxies
    and belongs in no galaxy-scale plot.  The one Group quantity used is
    ``Group_M_Crit200``, attached to each galaxy through ``SubhaloGroupNr`` and
    reported as ``m200c_central`` only for the galaxies that are actually their
    group's central; for a satellite it is NaN, because a satellite's host halo
    mass is not the x-axis of the SMHM relation.

    ``use_inrad`` selects ``SubhaloMassInRadType`` (mass inside twice the
    stellar half-mass radius, the closest thing to an observed aperture) over
    the total bound mass.  The two differ by ~0.2 dex for a typical galaxy,
    which is the size of the offsets people argue about in the SMHM relation,
    so the choice is recorded in the returned ``aperture`` key.

    The floor is a *particle count*, so it follows the run's real resolution.
    ``min_highres`` additionally cuts on ``SubhaloHighResStellarFraction``,
    which is the only reliable way to keep contaminated haloes from a zoom's
    padding region out of the plot.
    """
    if cat is None:
        cat = catalog.load(snap)
    if cat is None:
        return None
    pop = cat.population(
        min_star_particles=min_star_particles,
        use_inrad=use_inrad,
        centrals_only=centrals_only,
        min_highres=min_highres,
    )
    if pop is None:
        return None
    pop["z"] = snap.z
    pop["age_gyr"] = snap.age_gyr
    # ``m200c`` on a satellite is its host's; only the central's is the SMHM
    # x-axis.  Point the plotting name at the masked version.
    if "m200c_central" in pop:
        pop["m200c_all"] = pop["m200c"]
        pop["m200c"] = pop["m200c_central"]
    if "central" in pop:
        pop["is_central"] = pop["central"]
    try:
        pop["target_index"] = cat.target_index()
    except Exception:
        pop["target_index"] = None
    # one BH per galaxy for the M_BH relations; pop["mbh"] is the sum of all its BHs
    mmax, note = most_massive_bh(snap, cat)
    if mmax is not None:
        pop["mbh_max"] = mmax[pop["subhalo_index"]]
    if note:
        print("  [scaling] most massive BH per subhalo: %s" % note)
    return pop


def _population_mbh(pop):
    """``(M_BH, legend text)`` for the population points: the most massive BH of
    each subhalo, or the summed mass, named as such, when that is not available."""
    if "mbh_max" in pop:
        return pop["mbh_max"], "most massive BH of each subhalo"
    return pop["mbh"], "SUM of all BHs of each subhalo"


# ---------------------------------------------------------------------------
# Individual relation plots
# ---------------------------------------------------------------------------


def _aperture_label(hist):
    """How to describe the aperture the track was measured in.

    A catalogue history has none -- Subfind's own boundary is the aperture --
    and printing ``M* < nan kpc`` on the figure is worse than saying so.
    """
    radii = np.asarray(hist.get("_radii_kpc", []), dtype=np.float64)
    if radii.size and np.isfinite(radii).any():
        return r"$M_\star<%g$ kpc" % float(np.nanmax(radii))
    return "Subfind aperture"


def _track_colour(fig, ax, x, y, z, label=None, cmap="viridis", s=22):
    """Scatter an evolutionary track colour-coded by redshift, joined by a line."""
    good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    ax.plot(x[good], y[good], "-", color=PALETTE["grey"], lw=0.8, zorder=2)
    sc = ax.scatter(x[good], y[good], c=z[good], cmap=cmap, s=s, zorder=3, edgecolor="k", linewidth=0.3, label=label)
    return sc


#: running medians: bins this wide in log x, drawn only where a bin holds at least this many galaxies
MEDIAN_BIN_DEX = 0.5
MEDIAN_MIN_COUNT = 5


def binned_median(logx, logy, width=MEDIAN_BIN_DEX, min_count=MEDIAN_MIN_COUNT):
    """(median log x, median log y) per ``width``-dex bin of ``logx`` with at
    least ``min_count`` points (bins start at a multiple of ``width``)."""
    logx, logy = np.asarray(logx, dtype=np.float64), np.asarray(logy, dtype=np.float64)
    if logx.size == 0:
        return np.zeros(0), np.zeros(0)
    edges = np.arange(np.floor(logx.min() / width) * width, logx.max() + width, width)
    cen, med = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (logx >= lo) & (logx < hi)
        if b.sum() >= min_count:
            cen.append(np.median(logx[b]))
            med.append(np.median(logy[b]))
    return np.array(cen), np.array(med)


def plot_smhm(hist, units, outpath, pop=None, title=None):
    """Stellar mass -- halo mass, with Moster+13 and Behroozi+13.

    (a) the target galaxy's track against M200c.  (b) every central galaxy of
    the final snapshot against its **FoF group mass** (``GroupMass``), one point
    per group (a satellite's group mass is its host's, so satellites are left
    out), with the target galaxy as a large circle and their running median
    (:func:`binned_median`).  The published relations
    are against M200c/Mvir; the FoF mass is typically ~10-20 % larger.  A
    relation drawn at a redshift beyond the range its fit is constrained over
    (``obs.MOSTER13_Z_RANGE``, ``obs.BEHROOZI13_Z_RANGE``) is dashed and labelled
    "extrapolated"."""
    R = float(np.max(hist["_radii_kpc"]))
    mh = hist.get("mhalo_msun")
    ms = history.key(hist, "mstar", R)
    if mh is None or not np.isfinite(mh).any():
        print("  [scaling] no halo masses (group catalogue missing) -- skipping SMHM")
        return None

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))

    grid = np.logspace(8.5, 13.5, 200)
    # Panel (a) shows the whole track, so anchor its reference curves at z = 0;
    # panel (b) is one snapshot, so anchor them at that snapshot's redshift.
    z_pop = float(pop["z"]) if (pop is not None and pop.get("count")) else float(np.nanmin(hist["z"]))
    for a, zref in zip(ax, (0.0, z_pop)):
        for f, name, col, zrange in (
            (obs.moster13_smhm, "Moster+13", PALETTE["blue"], obs.MOSTER13_Z_RANGE),
            (obs.behroozi13_smhm, "Behroozi+13", PALETTE["vermillion"], obs.BEHROOZI13_Z_RANGE),
        ):
            y = f(grid, z=zref)
            # dashed where the fit is used beyond the redshifts its data constrain
            extrap = not (zrange[0] <= zref <= zrange[1])
            a.plot(grid, y, color=col, lw=1.3, ls="--" if extrap else "-",
                   label=r"%s ($z=%.1f$%s)" % (name, zref, r", extrapolated: fit to $z \leq %g$" % zrange[1] if extrap else ""))
            lo, hi = obs.scatter_band(y, 0.2)
            shade_band(a, grid, lo, hi, col, alpha=0.12)
        a.plot(grid, grid * units.OmegaBaryon / units.Omega0, color=PALETTE["grey"], ls=":", lw=1.0, label=r"$f_{\rm b}\,M_{\rm h}$")
        draw_smhm_2019(a, grid, zref)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylabel(r"$M_\star$ [M$_\odot$]")
    ax[0].set_xlabel(r"$M_{\rm 200c}$ [M$_\odot$]")
    ax[1].set_xlabel(r"$M_{\rm group}$ (FoF) [M$_\odot$]")

    sc = _track_colour(fig, ax[0], mh, ms, hist["z"], label="central, this run")
    fig.colorbar(sc, ax=ax[0], label="redshift")
    ax[0].legend(loc="upper left", fontsize=7)
    label_panel(ax[0], "(a) track of the central (%s)" % _aperture_label(hist), loc="lower right")

    xlo_b, xhi_b = 10 ** 8.5, 10 ** 13.5
    if pop is not None and pop["count"]:
        xg = pop.get("mgroup_central")
        xkey = "M_group"
        if xg is None:   # catalogue without GroupMass: fall back to M200c
            xg, xkey = pop.get("m200c"), "M200c"
        if xg is not None:
            ok = np.isfinite(xg) & (xg > 0) & (pop["mstar"] > 0)
            ax[1].scatter(xg[ok], pop["mstar"][ok], s=6, color=PALETTE["black"], alpha=0.7, lw=0,
                          label=r"centrals, $z=%.2f$ (%d)" % (pop["z"], ok.sum()))
            if ok.any():
                xlo_b = min(xlo_b, 10 ** np.floor(np.log10(np.min(xg[ok]))))
                xhi_b = max(xhi_b, 10 ** np.ceil(np.log10(np.max(xg[ok]))))
                cen, med = binned_median(np.log10(xg[ok]), np.log10(pop["mstar"][ok]))
                if len(cen):
                    ax[1].plot(10 ** cen, 10 ** med, color=PALETTE["green"], lw=1.8,
                               label=r"median (0.5 dex bins with $\geq$%d)" % MEDIAN_MIN_COUNT)
            ti = pop.get("target_index")
            hit = np.where(np.asarray(pop.get("subhalo_index", [])) == ti)[0] if ti is not None else []
            if len(hit) and np.isfinite(xg[hit[0]]):
                ax[1].scatter(xg[hit[0]], pop["mstar"][hit[0]], s=110, color=PALETTE["vermillion"], edgecolor="k",
                              lw=0.8, zorder=5, label="target galaxy")
            if xkey != "M_group":
                ax[1].set_xlabel(r"$M_{\rm 200c}$ [M$_\odot$] (no GroupMass in the catalogue)")
    ax[1].legend(loc="upper left", fontsize=7)
    label_panel(ax[1], "(b) population at the final snapshot", loc="lower right")

    ax[0].set_xlim(10 ** 8.5, 10 ** 13.5)
    ax[1].set_xlim(xlo_b, xhi_b)
    for a in ax:
        a.set_ylim(1e4, 1e12)
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_mbh_mstar(hist, units, outpath, pop=None, title=None):
    """M_BH -- M_star, with the local relations, Pacucci+23 and the JWST BHs (:func:`draw_bh_jwst`)."""
    R = float(np.max(hist["_radii_kpc"]))
    ms = history.key(hist, "mstar", R)
    mb = hist.get("bh_mass_msun")
    if mb is None or not np.isfinite(mb).any():
        print("  [scaling] no BH masses -- skipping M_BH-M_star")
        return None

    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.2))
    grid = np.logspace(6.0, 12.0, 200)

    for a in ax:
        y = obs.kormendy_ho13_mbh_mbulge(grid)
        a.plot(grid, y, color=PALETTE["vermillion"], lw=1.3, label="Kormendy & Ho 13 (bulges)")
        lo, hi = obs.scatter_band(y, obs.KORMENDY_HO_13_SCATTER)
        shade_band(a, grid, lo, hi, PALETTE["vermillion"], alpha=0.12)

        y = obs.reines_volonteri15_agn(grid)
        a.plot(grid, y, color=PALETTE["blue"], lw=1.3, label="Reines & Volonteri 15 (AGN)")
        lo, hi = obs.scatter_band(y, obs.REINES_VOLONTERI_15_SCATTER)
        shade_band(a, grid, lo, hi, PALETTE["blue"], alpha=0.12)

        a.plot(grid, obs.reines_volonteri15_local(grid), color=PALETTE["green"], lw=1.0, ls="--", label="Reines & Volonteri 15 (local E)")

        draw_bh_jwst(a, grid)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(r"$M_\star$ [M$_\odot$]")
        a.set_ylabel(r"$M_{\rm BH}$ [M$_\odot$]")
        a.set_xlim(1e6, 1e12)
        a.set_ylim(1e3, 1e11)
        label_ratio_lines(a)

    sc = _track_colour(fig, ax[0], ms, mb, hist["z"], label="central, this run")
    fig.colorbar(sc, ax=ax[0], label="redshift")
    ax[0].legend(loc="upper left", fontsize=6.5)
    label_panel(ax[0], "(a) evolutionary track", loc="lower right")

    if pop is not None and pop["count"]:
        mbh, what = _population_mbh(pop)
        m = mbh > 0
        if m.any():
            ax[1].scatter(pop["mstar"][m], mbh[m], s=16, color=PALETTE["black"], alpha=0.7, label=r"%s, $z=%.2f$" % (what, pop["z"]))
    ax[1].legend(loc="upper left", fontsize=6.5)
    label_panel(ax[1], "(b) population at the final snapshot", loc="lower right")

    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_mbh_sigma(hist, units, outpath, pop=None, title=None):
    """M_BH -- sigma, with Kormendy & Ho (2013)."""
    sig = hist.get("sigma_star_kms")
    mb = hist.get("bh_mass_msun")
    if sig is None or mb is None or not (np.isfinite(sig) & np.isfinite(mb)).any():
        print("  [scaling] no sigma or no BH -- skipping M_BH-sigma")
        return None

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    grid = np.logspace(0.7, 2.7, 200)
    y = obs.kormendy_ho13_mbh_sigma(grid)
    ax.plot(grid, y, color=PALETTE["vermillion"], lw=1.4, label="Kormendy & Ho 13")
    lo, hi = obs.scatter_band(y, obs.KORMENDY_HO_13_SCATTER)
    shade_band(ax, grid, lo, hi, PALETTE["vermillion"], alpha=0.14)

    sc = _track_colour(fig, ax, sig, mb, hist["z"], label="central, this run")
    fig.colorbar(sc, ax=ax, label="redshift")

    if pop is not None and pop["count"]:
        mbh, what = _population_mbh(pop)
        m = (mbh > 0) & np.isfinite(pop["sigma"])
        if m.any():
            ax.scatter(pop["sigma"][m], mbh[m], s=14, color=PALETTE["grey"], alpha=0.6, label="%s (final)" % what)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\sigma_\star$ [km s$^{-1}$]")
    ax.set_ylabel(r"$M_{\rm BH}$ [M$_\odot$]")
    ax.legend(loc="upper left", fontsize=7)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_main_sequence(hist, units, outpath, pop=None, title=None):
    """SFR -- M_star, with the Speagle+14 main sequence at several epochs."""
    R = float(np.max(hist["_radii_kpc"]))
    ms = history.key(hist, "mstar", R)
    sfr = history.key(hist, "sfr", R)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
    grid = np.logspace(5.5, 11.5, 200)

    zshow = [z for z in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0) if z <= np.nanmax(hist["z"]) + 2]
    for a in ax:
        for zz in zshow:
            t = float(units.age_gyr(1.0 / (1.0 + zz)))
            a.plot(grid, obs.speagle14_main_sequence(grid, t), lw=1.0, alpha=0.8, label=r"Speagle+14 $z=%g$" % zz)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(r"$M_\star$ [M$_\odot$]")
        a.set_ylabel(r"SFR [M$_\odot$ yr$^{-1}$]")
        a.set_xlim(10 ** 5.5, 10 ** 11.5)

    sc = _track_colour(fig, ax[0], ms, sfr, hist["z"], label="central, this run")
    fig.colorbar(sc, ax=ax[0], label="redshift")
    ax[0].legend(loc="upper left", fontsize=6.5, ncol=2)
    label_panel(ax[0], "(a) track", loc="lower right")

    if pop is not None and pop["count"]:
        m = pop["sfr"] > 0
        ax[1].scatter(pop["mstar"][m], pop["sfr"][m], s=14, color=PALETTE["black"], alpha=0.6, label=r"subhaloes, $z=%.2f$" % pop["z"])
        q = ~m
        if q.any():
            ax[1].scatter(pop["mstar"][q], np.full(q.sum(), 1e-5), s=14, marker="v", color=PALETTE["grey"], alpha=0.6, label="SFR = 0")
    ax[1].legend(loc="upper left", fontsize=6.5)
    label_panel(ax[1], "(b) population at the final snapshot", loc="lower right")

    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_mzr(hist, units, outpath, pop=None, title=None):
    """Mass -- metallicity.

    (a) the target galaxy's gas track over time against the z = 0 relations
        (Tremonti+04 / Andrews+13).  The history has only the total Z, so
        12+log(O/H) assumes a solar O/Z ratio -- read the offset, not the
        absolute normalisation.
    (b) the clean-central population of the last snapshot, 12+log(O/H) from the
        oxygen mass fraction within R_1/2 (mass- and SFR-weighted), against the
        JWST relations (Curti+24, Nakajima+23, Chemerynska+24); see
        :func:`metallicity.draw_gas_mzr`.  ``pop['_metal']`` carries that
        sample; without it (or without the O fractions) the old panel is drawn:
        every galaxy's total Z, converted with the solar O/Z.
    (c) dust-to-gas against O/H (:func:`metallicity.draw_dgr`), when the
        catalogue has the dust fields.
    """
    from . import metallicity

    R = float(np.max(hist["_radii_kpc"]))
    ms = history.key(hist, "mstar", R)
    Zg = history.key(hist, "Zgas", R)
    if not np.isfinite(Zg).any():
        print("  [scaling] no GFM_Metallicity -- skipping MZR")
        return None

    mp = pop.get("_metal") if pop else None
    fig, ax = plt.subplots(1, 3, figsize=(16.0, 4.4))
    grid = np.logspace(7.0, 11.5, 200)

    a = ax[0]
    a.plot(grid, obs.tremonti04_mzr(grid), color=PALETTE["vermillion"], lw=1.3, label="Tremonti+04 (strong line)")
    a.plot(grid, obs.andrews_martini13_mzr(grid), color=PALETTE["blue"], lw=1.3, ls="--", label=r"Andrews & Martini 13 ($T_e$)")
    a.axhline(obs.OH_SOLAR, color=PALETTE["grey"], ls=":", lw=0.9)
    a.text(grid[5], obs.OH_SOLAR + 0.03, "solar", fontsize=7, color=PALETTE["grey"])
    a.set_xscale("log")
    a.set_xlabel(r"$M_\star$ [M$_\odot$]")
    a.set_ylabel(r"$12+\log({\rm O/H})$ (total Z, solar O/Z)")
    a.set_ylim(6.5, 9.5)
    sc = _track_colour(fig, a, ms, obs.logOH_from_Zmass(Zg), hist["z"], label="this galaxy (gas)")
    fig.colorbar(sc, ax=a, label="redshift")
    a.set_yscale("linear")
    a.legend(loc="lower right", fontsize=7)
    label_panel(a, "(a) track over time, $z$ = 0 relations")

    b = ax[1]
    if mp is not None and metallicity.draw_gas_mzr(b, mp):
        b.legend(loc="lower right", fontsize=6.5)
        label_panel(b, r"(b) clean centrals at $z=%.2f$, JWST relations" % pop["z"])
    else:
        if pop is not None and pop["count"] and "Zgas" in pop:
            m = pop["Zgas"] > 0
            b.scatter(pop["mstar"][m], obs.logOH_from_Zmass(pop["Zgas"][m]), s=14, color=C["gas"], alpha=0.7, label="gas")
        if pop is not None and pop["count"] and "Zstar" in pop:
            m = pop["Zstar"] > 0
            b.scatter(pop["mstar"][m], obs.logOH_from_Zmass(pop["Zstar"][m]), s=14, color=C["stars"], alpha=0.7, marker="s", label="stars")
        b.set_xscale("log")
        b.set_xlabel(r"$M_\star$ [M$_\odot$]")
        b.set_ylabel(r"$12+\log({\rm O/H})$ (total Z, solar O/Z)")
        b.legend(loc="lower right", fontsize=7)
        label_panel(b, r"(b) population at $z=%.2f$ (no O fractions in the catalogue)" % (pop["z"] if pop else np.nan))

    d = ax[2]
    if mp is not None and metallicity.draw_dgr(d, mp):
        d.legend(loc="lower right", fontsize=6.5)
        label_panel(d, "(c) dust-to-gas vs O/H")
    else:
        d.text(0.5, 0.5, "no dust fields in the catalogue", transform=d.transAxes, ha="center", color="0.5")
        label_panel(d, "(c) dust-to-gas vs O/H")

    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_gas_fraction_and_size(hist, units, outpath, pop=None, title=None):
    """Gas fraction and stellar size against stellar mass."""
    R = float(np.max(hist["_radii_kpc"]))
    ms = history.key(hist, "mstar", R)

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.0))

    sc = _track_colour(fig, ax[0], ms, hist.get("fgas", np.full_like(ms, np.nan)), hist["z"])
    fig.colorbar(sc, ax=ax[0], label="redshift")
    ax[0].set_xscale("log")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_xlabel(r"$M_\star$ [M$_\odot$]")
    ax[0].set_ylabel(r"$f_{\rm gas}$")
    label_panel(ax[0], "(a) gas fraction")

    rh = hist.get("rhalf_star_kpc")
    if rh is not None and np.isfinite(rh).any():
        sc = _track_colour(fig, ax[1], ms, rh, hist["z"])
        fig.colorbar(sc, ax=ax[1], label="redshift")
    if pop is not None and pop["count"] and "rhalf_star" in pop:
        m = pop["rhalf_star"] > 0
        ax[1].scatter(pop["mstar"][m], pop["rhalf_star"][m], s=12, color=PALETTE["grey"], alpha=0.6, label="subhaloes (final)")
        ax[1].legend(fontsize=7)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel(r"$M_\star$ [M$_\odot$]")
    ax[1].set_ylabel(r"$R_{1/2,\star}$ [kpc]")
    label_panel(ax[1], "(b) stellar half-mass radius")

    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_btfr(hist, units, outpath, title=None):
    """Baryonic Tully-Fisher, using the circular velocity at the outer aperture."""
    R = float(np.max(hist["_radii_kpc"]))
    v = history.key(hist, "vcirc", R)
    mb = history.key(hist, "mstar", R) + history.key(hist, "mgas", R)
    if not np.isfinite(v).any():
        return None

    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    grid = np.logspace(0.7, 2.6, 100)
    ax.plot(grid, obs.mcgaugh12_btfr(grid), color=PALETTE["vermillion"], lw=1.3, label=r"McGaugh 12: $M_{\rm bar}=47V^4$")
    lo, hi = obs.scatter_band(obs.mcgaugh12_btfr(grid), 0.12)
    shade_band(ax, grid, lo, hi, PALETTE["vermillion"], alpha=0.14)
    sc = _track_colour(fig, ax, v, mb, hist["z"], label="central, this run")
    fig.colorbar(sc, ax=ax, label="redshift")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$v_{\rm circ}(<%g\ {\rm kpc})$ [km s$^{-1}$]" % R)
    ax.set_ylabel(r"$M_\star+M_{\rm gas}$ [M$_\odot$]")
    ax.legend(loc="upper left", fontsize=7)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_all(hist, units, outdir, pop=None, prefix="scaling", title=None):
    """Produce every scaling-relation figure this module knows how to make."""
    import os

    made = []
    for name, fn in (
        ("smhm", plot_smhm),
        ("mbh_mstar", plot_mbh_mstar),
        ("main_sequence", plot_main_sequence),
        ("mzr", plot_mzr),
        ("gasfrac_size", plot_gas_fraction_and_size),
    ):
        p = fn(hist, units, os.path.join(outdir, "%s_%s.png" % (prefix, name)), pop=pop, title=title)
        if p:
            made.append(p)
    for name, fn in (("mbh_sigma", plot_mbh_sigma), ("btfr", plot_btfr)):
        try:
            p = fn(hist, units, os.path.join(outdir, "%s_%s.png" % (prefix, name)), title=title) if fn is plot_btfr else fn(
                hist, units, os.path.join(outdir, "%s_%s.png" % (prefix, name)), pop=pop, title=title
            )
            if p:
                made.append(p)
        except Exception as exc:  # a missing field should not kill the batch
            print("  [scaling] %s failed: %s" % (name, exc))
    return made


# ---------------------------------------------------------------------------
# Fig 29: every FoF group at several redshifts (after Aklant's BRAHMA / DREAMS
# panels: one column per target redshift, one point per FoF group)
# ---------------------------------------------------------------------------

#: target redshifts for fig 29; each takes the nearest snapshot within POP_DZ
POP_TARGET_Z = (14.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.0)
POP_DZ = 0.5
POP_NCOL = 4


def population_snapshots(output_dir, units=None, ncol=POP_NCOL, targets=POP_TARGET_Z, dz=POP_DZ):
    """Snapshots for fig 29: for each target redshift the nearest snapshot with a
    group catalogue, if within ``dz``; then at most ``ncol`` of those, spread
    evenly and always including the lowest redshift.  Returns ``[(num, z,
    target)]``, highest redshift first."""
    zs = {}
    for n in io.available_snapshots(output_dir):
        try:
            io.group_files(output_dir, n)      # raises FileNotFoundError when there is no catalogue
        except FileNotFoundError:
            continue
        try:
            zs[n] = io.Snapshot(output_dir, n, units=units).z
        except Exception:
            continue
    if not zs:
        return []
    nums = np.array(sorted(zs))
    zarr = np.array([zs[n] for n in nums])
    picked = []
    for zt in targets:
        k = int(np.argmin(np.abs(zarr - zt)))
        if abs(zarr[k] - zt) <= dz and nums[k] not in [p[0] for p in picked]:
            picked.append((int(nums[k]), float(zarr[k]), float(zt)))
    if len(picked) > ncol:
        idx = np.unique(np.round(np.linspace(0, len(picked) - 1, ncol)).astype(int))
        picked = [picked[i] for i in idx]
    return sorted(picked, key=lambda p: -p[1])


def group_population(snap):
    """One row per FoF group of ``snap`` (physical Msun, not Msun/h): total mass
    ``GroupMass``, stellar mass ``GroupMassType[:,4]`` (all stars in the group,
    as Aklant's panels), gas metallicity ``GroupGasMetallicity`` / Z_sun (the
    build's GFM value), whether low-res particles (types 2, 3) are in it, and
    per group the most massive BH and the largest individual ``BH_Mdot``.

    BHs are given to groups by the group-ordered snapshot (``GroupOffsetType`` /
    ``GroupLenType`` for type 5).  That is trusted only if most assigned BHs sit
    within 2 R200c of their group (else the BH columns are NaN and ``note`` says
    why).  The target galaxy's group is ``target_group``."""
    from .metallicity import solar_z

    cat = catalog.Catalog(snap.output_dir, snap.num, units=snap.units, a=snap.a,
                          grp_fields=catalog.GROUP_FIELDS + ("GroupGasMetallicity",))
    n = cat.n_grp
    out = {"z": snap.z, "count": n, "note": []}
    if n == 0:
        return out
    u, M, L = snap.units, snap.units.mass_to_msun, snap.units.length_to_kpc(snap.a)
    mt = np.asarray(cat.g("masstype"), dtype=np.float64)
    out["mgroup_msun"] = np.asarray(cat.g("mass"), dtype=np.float64) * M
    out["mstar_msun"] = mt[:, io.PT_STAR] * M
    out["contaminated"] = (mt[:, 2] + mt[:, 3]) > 0 if mt.shape[1] > 3 else np.zeros(n, dtype=bool)
    zg = cat.g("GroupGasMetallicity")
    out["zgas_solar"] = (np.asarray(zg, dtype=np.float64) / solar_z(snap)) if zg is not None else np.full(n, np.nan)
    if zg is None:
        out["note"].append("no GroupGasMetallicity")

    out["mbh_max_msun"] = np.full(n, np.nan)
    out["mdot_max_msun_per_yr"] = np.full(n, np.nan)
    lt, ot = cat.g("lentype"), cat.g("offsettype")
    bh = snap.part(io.PT_BH, ["Coordinates", "BH_Mass", "BH_Mdot"])
    if bh.get("count") and lt is not None and "BH_Mass" in bh:
        lt = np.asarray(lt, dtype=np.int64)[:, io.PT_BH]
        ot = (np.asarray(ot, dtype=np.int64)[:, io.PT_BH] if ot is not None
              else np.concatenate([[0], np.cumsum(lt)[:-1]]))
        mb = np.asarray(bh["BH_Mass"], dtype=np.float64) * M
        md = (np.asarray(bh["BH_Mdot"], dtype=np.float64) * u.mdot_to_msun_per_yr if "BH_Mdot" in bh
              else np.full(mb.size, np.nan))
        gpos = np.asarray(cat.g("pos"), dtype=np.float64)
        r200 = cat.g("r200c")
        r200 = np.asarray(r200, dtype=np.float64) * L if r200 is not None else np.full(n, np.inf)
        near, total = 0, 0
        for g in np.nonzero(lt > 0)[0]:
            sl = slice(int(ot[g]), int(ot[g] + lt[g]))
            if sl.stop > mb.size:
                continue
            r = io.radius_from(bh["Coordinates"][sl], gpos[g], snap.boxsize) * L
            near += int(np.sum(r <= (2.0 * r200[g] if r200[g] > 0 else np.inf)))
            total += r.size
            out["mbh_max_msun"][g] = mb[sl].max()
            out["mdot_max_msun_per_yr"][g] = np.nanmax(md[sl]) if np.isfinite(md[sl]).any() else np.nan
        if total and near < 0.5 * total:
            out["mbh_max_msun"][:] = np.nan
            out["mdot_max_msun_per_yr"][:] = np.nan
            out["note"].append("snapshot not group-ordered (%d of %d BHs within 2 R200c of their group): BH rows empty"
                               % (near, total))
    elif bh.get("count"):
        out["note"].append("no GroupLenType: BHs not assigned to groups")

    out["target_group"] = None
    try:
        j = cat.target_index()
        gn = cat.group_of()
        if j is not None and gn is not None:
            out["target_group"] = int(gn[j])
    except Exception:
        pass
    return out


def plot_population_redshifts(output_dir, units, outpath, title=None, ncol=POP_NCOL):
    """Fig 29: every FoF group at up to ``ncol`` redshifts (columns, chosen by
    :func:`population_snapshots`).  Rows: (a) M_star vs M_group; (b) largest
    individual BH accretion rate vs M_group; (c) most massive BH vs M_star with
    the local relations of fig 05; (d) gas metallicity vs M_star.  Groups with
    low-res particles are open grey circles (in a zoom they are the padding
    region, not galaxies); the target galaxy's group is the large circle.  All
    group quantities, as in Aklant's panels, so a group with satellites counts
    their stars too."""
    picks = population_snapshots(output_dir, units, ncol=ncol)
    if not picks:
        print("  [scaling] fig 29: no snapshot with a group catalogue near the target redshifts")
        return None
    pops = []
    for num, z, zt in picks:
        snap = io.Snapshot(output_dir, num, units=units)
        pops.append((zt, snap, group_population(snap)))

    rows = (("mgroup_msun", "mstar_msun", r"$M_{\rm group}$ [M$_\odot$]", r"$M_{\star,\rm group}$ [M$_\odot$]",
             "(a) stars vs halo"),
            ("mgroup_msun", "mdot_max_msun_per_yr", r"$M_{\rm group}$ [M$_\odot$]",
             r"max individual $\dot M_{\rm BH}$ [M$_\odot$ yr$^{-1}$]", "(b) fastest-accreting BH"),
            ("mstar_msun", "mbh_max_msun", r"$M_{\star,\rm group}$ [M$_\odot$]", r"most massive $M_{\rm BH}$ [M$_\odot$]",
             "(c) most massive BH"),
            ("mstar_msun", "zgas_solar", r"$M_{\star,\rm group}$ [M$_\odot$]", r"$Z_{\rm gas,group}/Z_\odot$",
             "(d) gas metallicity"))
    nc = len(pops)
    fig, ax = plt.subplots(len(rows), nc, figsize=(3.3 * nc + 0.8, 3.0 * len(rows) + 0.6), squeeze=False)
    grid = np.logspace(5.0, 14.5, 300)
    for r, (xk, yk, xl, yl, lab) in enumerate(rows):
        allx = np.concatenate([p[xk][np.isfinite(p[xk]) & (p[xk] > 0)] for _, _, p in pops if p.get("count")] or [[]])
        ally = np.concatenate([p[yk][np.isfinite(p[yk]) & (p[yk] > 0)] for _, _, p in pops if p.get("count")] or [[]])
        for c, (zt, snap, p) in enumerate(pops):
            a = ax[r, c]
            a.set_xscale("log")
            a.set_yscale("log")
            if p.get("count"):
                x, y = p[xk], p[yk]
                ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
                cl, ct = ok & ~p["contaminated"], ok & p["contaminated"]
                a.scatter(x[ct], y[ct], s=7, facecolor="none", edgecolor=PALETTE["grey"], lw=0.5, rasterized=True,
                          label="has low-res particles (%d)" % ct.sum())
                a.scatter(x[cl], y[cl], s=5, color="k", lw=0, rasterized=True, label="high-res groups (%d)" % cl.sum())
                tg = p.get("target_group")
                if tg is not None and tg < x.size and ok[tg]:
                    a.scatter([x[tg]], [y[tg]], s=110, facecolor=PALETTE["vermillion"], edgecolor="white", lw=1.2,
                              zorder=5, label="target galaxy's group")
            if r == 0:
                draw_smhm_2019(a, grid, snap.z, labels=(c == 0))
                if c == 0:
                    a.legend(fontsize=5.5, loc="lower right")
            if r == 2:
                draw_bh_jwst(a, grid, labels=(c == 0))
                yk_ = obs.kormendy_ho13_mbh_mbulge(grid)
                lo, hi = obs.scatter_band(yk_, obs.KORMENDY_HO_13_SCATTER)
                shade_band(a, grid, lo, hi, PALETTE["vermillion"], alpha=0.12)
                a.plot(grid, yk_, color=PALETTE["vermillion"], lw=1.0, label="Kormendy & Ho 13")
                yr = obs.reines_volonteri15_agn(grid)
                lo, hi = obs.scatter_band(yr, obs.REINES_VOLONTERI_15_SCATTER)
                shade_band(a, grid, lo, hi, PALETTE["blue"], alpha=0.12)
                a.plot(grid, yr, color=PALETTE["blue"], lw=1.0, label="Reines & Volonteri 15 (AGN)")
                if c == 0:
                    a.legend(fontsize=6, loc="lower right")
            if allx.size:
                a.set_xlim(allx.min() / 2.0, allx.max() * 2.0)
            if ally.size:
                a.set_ylim(ally.min() / 3.0, ally.max() * 3.0)
            if r == 2:   # keep the JWST BHs (M* 4e7-3e9, M_BH 2e6-4e7) in view
                x0, x1 = a.get_xlim()
                y0, y1 = a.get_ylim()
                a.set_xlim(min(x0, 1e7), max(x1, 1e10))
                a.set_ylim(min(y0, 3e5), max(y1, 3e8))
                label_ratio_lines(a)
            if r == 0:
                a.set_title("target $z$ = %g (snap %d, $z$ = %.2f)" % (zt, snap.num, snap.z), fontsize=8)
            a.set_xlabel(xl, fontsize=8)
            if c == 0:
                a.set_ylabel(yl, fontsize=8)
                label_panel(a, lab)
            if p.get("note") and r == 1:
                a.text(0.02, 0.02, "; ".join(p["note"]), transform=a.transAxes, fontsize=5.5, va="bottom",
                       color=PALETTE["grey"], wrap=True)
    fig.suptitle("%s  every FoF group, nearest snapshot within |dz| <= %g of each target; physical Msun"
                 % (title or "", POP_DZ), y=0.997, fontsize=9)
    fig.tight_layout()
    return savefig(fig, outpath)


# ---------------------------------------------------------------------------
# Published references shared by figs 05 and 29
# ---------------------------------------------------------------------------


def draw_smhm_2019(a, grid, z, labels=True):
    """Behroozi+19 (UniverseMachine) at ``z`` and Moster+18 (EMERGE) at the nearest
    tabulated redshift, both against peak virial mass.  B19 is solid only where
    its fit holds (10^10.5 <= Mpeak <= 10^15, z <= 10) and dashed elsewhere; above
    the first maximum of the curve (the high-z fit turns over) it is not drawn,
    nor at all beyond z = 12."""
    if z <= 12.0:
        y = obs.behroozi19_smhm(grid, z)
        up = np.diff(np.log10(y)) > 0
        stop = len(grid) if up.all() else int(np.argmin(up)) + 1
        g, y = grid[:stop], y[:stop]
        lo, hi = obs.BEHROOZI19_MPEAK_RANGE
        fit = (g >= lo) & (g <= hi) & (obs.BEHROOZI19_Z_RANGE[0] <= z <= obs.BEHROOZI19_Z_RANGE[1])
        a.plot(g, y, color=PALETTE["black"], lw=1.0, ls="--",
               label=("Behroozi+19, extrapolated" if labels else None))
        if fit.any():
            a.plot(g[fit], y[fit], color=PALETTE["black"], lw=1.6,
                   label=(r"Behroozi+19 (UniverseMachine), $z=%.1f$" % z if labels else None))
    zr = obs.moster18_row_z(z)
    a.plot(grid, obs.moster18_smhm(grid, zr), color=PALETTE["black"], lw=1.1, ls=":",
           label=(r"Moster+18 (EMERGE), $z=%g$%s" % (zr, " (highest tabulated)" if z > 8.5 else "") if labels else None))


def draw_bh_jwst(a, grid, labels=True, ratios=(0.1, 0.02, 1e-3)):
    """Pacucci+23 JWST AGN relation (z = 4-7, +-0.69 dex), the individual high-z
    BHs UHZ1, CEERS-1019 and GN-z11 with their quoted ranges, and constant
    M_BH/M* guide lines."""
    y = obs.pacucci23_mbh_mstar(grid)
    lo, hi = obs.scatter_band(y, obs.PACUCCI_23_SCATTER)
    shade_band(a, grid, lo, hi, PALETTE["orange"], alpha=0.15)
    a.plot(grid, y, color=PALETTE["orange"], lw=1.4,
           label=(r"Pacucci+23, JWST AGN $z=4$-7 ($\pm$%.2f dex)" % obs.PACUCCI_23_SCATTER if labels else None))
    for r in ratios:
        a.plot(grid, r * grid, color=PALETTE["grey"], lw=0.6, alpha=0.7, gid="ratio:%g" % r)
    for name, z, lms, (mlo, mhi), lmb, (blo, bhi), ref in obs.JWST_BH_OBJECTS:
        a.errorbar([10 ** lms], [10 ** lmb], xerr=[[10 ** lms - 10 ** mlo], [10 ** mhi - 10 ** lms]],
                   yerr=[[10 ** lmb - 10 ** blo], [10 ** bhi - 10 ** lmb]], fmt="none", ecolor=PALETTE["orange"],
                   elinewidth=0.7, zorder=6)
        a.scatter([10 ** lms], [10 ** lmb], marker="*", s=120, color=PALETTE["yellow"], edgecolor="k", lw=0.7,
                  zorder=7)
        a.annotate("%s, $z$=%g" % (name, z), (10 ** lms, 10 ** lmb), xytext=(5, 3),
                   textcoords="offset points", fontsize=6, zorder=7)


def label_ratio_lines(a):
    """Write M_BH/M* = r on each guide line of :func:`draw_bh_jwst` once the axis
    limits are final: at 80 %, else 55 % or 30 % of the panel height (skipped if
    the line is off the panel at all three)."""
    (x0, x1), (y0, y1) = a.get_xlim(), a.get_ylim()
    for ln in a.get_lines():
        gid = ln.get_gid() or ""
        if not gid.startswith("ratio:"):
            continue
        r = float(gid.split(":")[1])
        for frac in (0.8, 0.55, 0.3):   # highest point of the line that is on the panel
            ylab = 10 ** (np.log10(y0) + frac * (np.log10(y1) - np.log10(y0)))
            x = ylab / r
            if x0 < x < x1 / 1.5:
                break
        else:
            continue
        (px0, py0), (px1, py1) = a.transData.transform([(x, ylab), (x * 2.0, ylab * 2.0)])
        ang = np.degrees(np.arctan2(py1 - py0, px1 - px0))
        a.text(x, ylab, r"$M_{\rm BH}/M_\star=%g$" % r, fontsize=6, color=PALETTE["grey"], rotation=ang,
               ha="center", va="bottom", rotation_mode="anchor")
