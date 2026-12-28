"""
Diagnostics for every black hole in the run, not just the target galaxy's.

The rest of the package follows *one* black hole -- the galaxy's own, see
:func:`galaxy.measure`.  This module looks at all of them:

  * :func:`bh_table` -- one row per BH particle in a snapshot: mass, accretion
    rate, Eddington ratio, the gas at the BH, the host galaxy, the offset from
    its centre, the cumulative feedback energy;
  * :func:`plot_population` -- the population at one snapshot (fig 16);
  * :func:`plot_tracks` -- every BH's history from ``blackhole_details``, with
    the mergers marked (fig 17).

The Eddington ratio uses the code's own denominator, ``BH_MdotEddington``,
when the snapshot has it, so it is exactly the simulation's lambda_Edd; the
package's :meth:`Units.eddington_ratio` otherwise.

Host galaxy: the subhalo whose centre is nearest in units of its own
:func:`galaxy.target_bh_radius_kpc` (five stellar half-mass radii, else
max(5 kpc, 0.1 R200c)), provided the BH is within that radius; -1 otherwise
("unhosted": wandering, ejected, or in a galaxy too small for Subfind).

Low-res BHs -- seeded in, or wandered into, low-resolution gas at the edge of
a zoom (see :mod:`lowres`) -- are numerical artefacts.  :func:`bh_table`
leaves them out by default and lists them in ``'_hidden_ids'``; the figures
and bh_table.txt say how many were hidden.
"""

from __future__ import annotations

import numpy as np

from . import arepo_io as io
from . import bh_logs
from . import catalog as cat_mod
from . import lowres
from .plotstyle import CYCLE, PALETTE, label_panel, plt, savefig
from .units import GAMMA, GAMMA_MINUS1

#: Columns of :func:`bh_table`, in the order :func:`write_bh_table` writes them.
TABLE_COLS = [
    "id", "mass_msun", "mdot_msun_per_yr", "eddington_ratio", "nH_cgs", "csnd_kms", "hsml_kpc",
    "host_subhalo", "host_is_central", "host_mstar_msun", "offset_kpc", "cum_egy_erg", "highres_frac",
]


def _subhalo_radii_kpc(cat):
    """target_bh_radius_kpc() for every subhalo at once (kpc, physical)."""
    n = cat.n_sub
    L = cat.units.length_to_kpc(cat.a)
    hr = cat.s("halfmassradtype")
    rhalf = np.asarray(hr, dtype=np.float64)[:, io.PT_STAR] * L if hr is not None else np.zeros(n)
    r200 = np.zeros(n)
    gn, g200 = cat.group_of(), cat.g("r200c")
    if gn is not None and g200 is not None and cat.n_grp:
        r200 = np.asarray(g200, dtype=np.float64)[np.clip(gn, 0, cat.n_grp - 1)] * L
    # the same rule as target_bh_radius_kpc(), vectorised
    return np.where(rhalf > 0, 5.0 * rhalf, np.maximum(5.0, 0.1 * r200))


def bh_table(snap, cat=None, hide_lowres=True):
    """One row per black hole in ``snap``.  Returns a dict of arrays (TABLE_COLS)
    plus ``'count'``; physical units throughout.

    ``highres_frac`` is the high-res mass fraction of the gas within BH_Hsml
    (NaN when the snapshot cannot tell, see :mod:`lowres`).  With
    ``hide_lowres`` the BHs below 0.5 are dropped; their IDs are in
    ``'_hidden_ids'`` either way."""
    u, a = snap.units, snap.a
    L, M = u.length_to_kpc(a), u.mass_to_msun
    d = snap.part(io.PT_BH, ["Coordinates", "ParticleIDs", "BH_Mass", "Masses", "BH_Mdot", "BH_MdotEddington",
                             "BH_Density", "BH_U", "BH_Hsml", "BH_CumEgyInjection_QM", "BH_CumEgyInjection_RM"])
    n = int(d.get("count", 0))
    if n == 0 or "Coordinates" not in d:
        return {"count": 0}

    mass = np.asarray(d.get("BH_Mass", d.get("Masses")), dtype=np.float64)
    t = {"count": n, "id": np.asarray(d["ParticleIDs"], dtype=np.int64), "mass_msun": mass * M}
    mdot = np.asarray(d["BH_Mdot"], dtype=np.float64) if "BH_Mdot" in d else np.full(n, np.nan)
    t["mdot_msun_per_yr"] = mdot * u.mdot_to_msun_per_yr
    if "BH_MdotEddington" in d:
        medd = np.asarray(d["BH_MdotEddington"], dtype=np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            t["eddington_ratio"] = np.where(medd > 0, mdot / medd, np.nan)   # the code's own lambda
        t["_eddington_source"] = "BH_MdotEddington"
    else:
        t["eddington_ratio"] = np.asarray(u.eddington_ratio(t["mdot_msun_per_yr"], t["mass_msun"]))
        t["_eddington_source"] = "Units.eddington_ratio"
    # BH_Density is comoving in the snapshot (the details log prints it physical)
    t["nH_cgs"] = np.asarray(d.get("BH_Density", np.full(n, np.nan)), dtype=np.float64) * u.density_to_nH_cgs(a)
    bhu = np.asarray(d.get("BH_U", np.full(n, np.nan)), dtype=np.float64)
    t["csnd_kms"] = np.sqrt(np.maximum(GAMMA * GAMMA_MINUS1 * bhu, 0.0)) * u.velocity_to_kms   # as blackhole_bondi_rate()
    t["hsml_kpc"] = np.asarray(d.get("BH_Hsml", np.full(n, np.nan)), dtype=np.float64) * L
    cum = np.zeros(n)
    for k in ("BH_CumEgyInjection_QM", "BH_CumEgyInjection_RM"):
        if k in d:
            cum = cum + np.asarray(d[k], dtype=np.float64)
    t["cum_egy_erg"] = cum * u.energy_to_erg if any(k in d for k in ("BH_CumEgyInjection_QM", "BH_CumEgyInjection_RM")) \
        else np.full(n, np.nan)

    # -- host galaxy ----------------------------------------------------------
    t["host_subhalo"] = np.full(n, -1, dtype=np.int64)
    t["host_is_central"] = np.zeros(n, dtype=bool)
    t["host_mstar_msun"] = np.full(n, np.nan)
    t["offset_kpc"] = np.full(n, np.nan)
    if cat is None:
        cat = cat_mod.load(snap)
    spos = cat.s("pos") if cat is not None and cat.n_sub else None
    if spos is not None:
        rlim = _subhalo_radii_kpc(cat)
        spos = np.asarray(spos, dtype=np.float64)
        cen = cat.is_central()
        mt = cat.s("massinradtype")
        mt = cat.s("masstype") if mt is None else mt
        for i in range(n):
            r = io.radius_from(spos, d["Coordinates"][i], snap.boxsize) * L
            j = int(np.argmin(r / np.maximum(rlim, 1e-30)))
            if r[j] <= rlim[j]:
                t["host_subhalo"][i] = j
                t["host_is_central"][i] = bool(cen[j])
                t["offset_kpc"][i] = float(r[j])
                if mt is not None:
                    t["host_mstar_msun"][i] = float(np.asarray(mt)[j, io.PT_STAR] * M)

    # -- low-res BHs ----------------------------------------------------------
    lr = lowres.classify(snap)
    t["highres_frac"] = np.asarray(lr["highres_frac"], dtype=np.float64)
    low = np.asarray(lr["lowres"], dtype=bool)
    t["_hidden_ids"] = [int(x) for x in t["id"][low]] if hide_lowres else []
    t["_lowres_ids"] = [int(x) for x in t["id"][low]]
    if hide_lowres and low.any():
        t = _rows(t, ~low)
    return t


def _rows(t, keep):
    """The table restricted to the rows in ``keep``."""
    out = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == keep.size else v)
           for k, v in t.items()}
    out["count"] = int(keep.sum())
    return out


def write_bh_table(path, table, snap=None):
    """Write :func:`bh_table` as an aligned text table, most massive first."""
    with open(path, "w") as fh:
        if snap is not None:
            fh.write("# black holes in %s (z = %.4g); lambda_Edd from %s\n"
                     % (snap, snap.z, table.get("_eddington_source", "?")))
        if table.get("_hidden_ids"):
            fh.write("# %d low-res BH(s) not listed (high-res gas fraction within BH_Hsml < %.1f): %s\n"
                     % (len(table["_hidden_ids"]), lowres.HIGHRESMASSFAC, " ".join(map(str, table["_hidden_ids"]))))
        fh.write("# %s\n" % "  ".join(TABLE_COLS))
        if not table.get("count"):
            return path
        for i in np.argsort(-table["mass_msun"]):
            fh.write("%d  %.5g  %.5g  %.4g  %.4g  %.4g  %.4g  %d  %d  %.5g  %.4g  %.4g  %.3f\n" % tuple(
                table[k][i] for k in TABLE_COLS))
    print("  [bh_population] wrote %s (%d black holes%s)" % (
        path, table["count"], ", %d low-res hidden" % len(table["_hidden_ids"]) if table.get("_hidden_ids") else ""))
    return path


def plot_population(table, outpath, snap=None, title=None):
    """Fig 16: every BH at one snapshot."""
    if not table.get("count"):
        print("  [bh_population] no black holes -- skipping the population figure")
        return None
    cen = table["host_is_central"]
    host = table["host_subhalo"] >= 0
    groups = ((host & cen, "in a central galaxy", PALETTE["blue"], "o"),
              (host & ~cen, "in a satellite", PALETTE["vermillion"], "s"),
              (~host, "no host galaxy", PALETTE["grey"], "x"))
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 8.0))

    def scatter(a, x, y, logx=True, logy=True):
        for m, lab, col, mk in groups:
            ok = m & np.isfinite(x) & np.isfinite(y) & ((x > 0) if logx else True) & ((y > 0) if logy else True)
            if ok.any():
                a.scatter(x[ok], y[ok], s=26, color=col, marker=mk, label="%s (%d)" % (lab, ok.sum()),
                          edgecolors="none" if mk != "x" else None)
        if logx:
            a.set_xscale("log")
        if logy:
            a.set_yscale("log")

    a = ax[0, 0]
    scatter(a, table["host_mstar_msun"], table["mass_msun"])
    a.set_xlabel(r"host $M_\star$ [M$_\odot$]")
    a.set_ylabel(r"$M_{\rm BH}$ [M$_\odot$]")
    a.legend(fontsize=7, loc="best")
    label_panel(a, "(a) BH mass vs host galaxy", loc="lower right")

    a = ax[0, 1]
    scatter(a, table["mass_msun"], table["eddington_ratio"])
    a.axhline(1.0, color=PALETTE["vermillion"], ls="--", lw=1.0)
    a.axhline(0.01, color=PALETTE["grey"], ls=":", lw=1.0)
    a.set_xlabel(r"$M_{\rm BH}$ [M$_\odot$]")
    a.set_ylabel(r"$\lambda_{\rm Edd}$ (%s)" % table.get("_eddington_source", ""))
    label_panel(a, "(b) Eddington ratio", loc="lower right")

    a = ax[1, 0]
    # A BH sitting exactly on its host's centre (offset 0) cannot go on a log
    # axis; draw everything below 10 pc at 10 pc and say so.
    floor = 0.01
    off = np.where(np.isfinite(table["offset_kpc"]), np.maximum(table["offset_kpc"], floor), np.nan)
    scatter(a, table["mass_msun"], off)
    a.axhline(floor, color=PALETTE["grey"], lw=0.6, ls=":")
    a.text(0.02, 0.04, "offsets < 10 pc drawn at 10 pc", transform=a.transAxes, fontsize=6.5, color=PALETTE["grey"])
    a.set_xlabel(r"$M_{\rm BH}$ [M$_\odot$]")
    a.set_ylabel("offset from the host centre [kpc]")
    label_panel(a, "(c) BH offsets", loc="lower right")

    a = ax[1, 1]
    scatter(a, table["nH_cgs"], table["mdot_msun_per_yr"])
    a.set_xlabel(r"$n_{\rm H}$ at the BH [cm$^{-3}$]")
    a.set_ylabel(r"$\dot M$ [M$_\odot$ yr$^{-1}$]")
    label_panel(a, "(d) accretion vs environment", loc="lower right")

    nh = len(table.get("_hidden_ids", []))
    ttl = "%d black holes" % table["count"] + ("; %d low-res hidden" % nh if nh else "") \
        + ("  (%s, z = %.2f)" % (snap.files[0].split("/")[-1], snap.z) if snap else "")
    fig.suptitle("%s  %s" % (title or "", ttl), y=0.995)
    fig.tight_layout()
    return savefig(fig, outpath)


def plot_tracks(details, mergers, units, outpath, params=None, max_bhs=20, nbins=120, title=None, hidden=0, summary=None):
    """Fig 17: the history of every BH (up to ``max_bhs``, most massive first)
    from ``blackhole_details``, dt-weighted onto a common time grid, with the
    mergers from ``blackhole_mergers`` marked.  ``hidden``: how many low-res
    BHs the caller already removed from ``details`` and ``mergers``.

    The details log holds the rate *before* the Eddington cap, so panels (b)
    and (c) draw the rate the BH actually got (capped as the build caps, see
    :func:`diagnostics._enforced_mdot`; needs ``summary`` for the Config) as
    solid lines and the pre-cap demand faint behind it."""
    from .diagnostics import _enforced_mdot

    if details["time"].size == 0:
        print("  [bh_population] blackhole_details empty -- skipping the BH tracks")
        return None
    ids = bh_logs.unique_bh_ids(details)
    peak = np.array([details["bh_mass"][details["id"] == i].max() for i in ids])
    order = ids[np.argsort(-peak)]
    shown = order[:max_bhs]
    t_all = details["time"]
    bins = np.linspace(t_all.min(), t_all.max(), nbins + 1)

    fields = ["bh_mass", "mdot", "mdot_used", "rho"]
    capped = False
    grown = "mdot_grown" in details
    faint = "logged, pre-cap" if grown else "pre-cap demand"
    actual = "actual (from growth)" if grown else "actual (capped)"
    fig, ax = plt.subplots(2, 2, figsize=(11.0, 7.6), sharex=True)
    ax = ax.ravel()
    for k, i in enumerate(shown):
        s = bh_logs.select_bh(details, i)
        raw_msun = s["mdot"] * units.mdot_to_msun_per_yr
        used, capped, cap_note = _enforced_mdot(raw_msun, s["bh_mass"] * units.mass_to_msun, units, params, summary,
                                                grown=s.get("mdot_grown"))
        s["mdot_used"] = used / units.mdot_to_msun_per_yr
        b = bh_logs.bin_details_by_time(s, bins, fields=fields)
        ok = b["count"] > 0
        tg = units.age_gyr(b["time"][ok])
        col = CYCLE[k % len(CYCLE)]
        ls = "-" if k < len(CYCLE) else "--"
        m = b["bh_mass"][ok] * units.mass_to_msun
        md = b["mdot_used"][ok] * units.mdot_to_msun_per_yr
        ax[0].plot(tg, m, color=col, ls=ls, lw=1.0, label=str(i))
        ax[1].plot(tg, np.where(md > 0, md, np.nan), color=col, ls=ls, lw=0.9)
        lam = units.eddington_ratio(md, m)
        ax[2].plot(tg, np.where(lam > 0, lam, np.nan), color=col, ls=ls, lw=0.9)
        if capped:
            mr = b["mdot"][ok] * units.mdot_to_msun_per_yr
            ax[1].plot(tg, np.where(mr > 0, mr, np.nan), color=col, ls=ls, lw=0.6, alpha=0.25)
            lr = units.eddington_ratio(mr, m)
            ax[2].plot(tg, np.where(lr > 0, lr, np.nan), color=col, ls=ls, lw=0.6, alpha=0.25)
        ax[3].plot(tg, b["rho"][ok] * units.density_to_nH_cgs(1.0), color=col, ls=ls, lw=0.9)   # details rho is physical
    if mergers is not None and np.size(mergers.get("time", [])):
        for tm in units.age_gyr(mergers["time"]):
            for a in ax:
                a.axvline(tm, color=PALETTE["grey"], lw=0.6, alpha=0.6)
    for a, lab, yl in ((ax[0], "(a) BH mass", r"$M_{\rm BH}$ [M$_\odot$]"),
                       (ax[1], "(b) accretion rate" + ("\nsolid: %s; faint: %s" % (actual, faint) if capped
                                                       else "\n(no Eddington cap in this build)"),
                        r"$\dot M$ [M$_\odot$ yr$^{-1}$]"),
                       (ax[2], r"(c) Eddington ratio" + ("\nsolid: actual; faint: %s" % faint if capped else ""),
                        r"$\lambda_{\rm Edd}$"),
                       (ax[3], "(d) gas density at the BH", r"$n_{\rm H}$ [cm$^{-3}$]")):
        a.set_yscale("log")
        a.set_ylabel(yl)
        label_panel(a, lab)
    ax[2].axhline(1.0, color=PALETTE["vermillion"], ls="--", lw=1.0)
    for a in ax[2:]:
        a.set_xlabel("age of universe [Gyr]")
    ax[0].legend(fontsize=6, ncol=2, loc="lower right", title="BH ID", title_fontsize=6)
    ttl = "%d black holes in blackhole_details%s%s; grey lines = mergers" % (
        ids.size, (", the %d most massive shown" % len(shown)) if ids.size > len(shown) else "",
        ("; %d low-res hidden" % hidden) if hidden else "")
    fig.suptitle("%s  %s" % (title or "", ttl), y=0.995)
    fig.tight_layout()
    return savefig(fig, outpath)


def _envelope(x, y, nmax=6000):
    """At most ~``nmax`` points of a long log series that keep its spikes: the
    minimum and the maximum of each chunk, in order.  Short series unchanged."""
    n = len(x)
    if n <= nmax:
        return x, y
    k = int(np.ceil(n / (nmax / 2.0)))
    m = (n // k) * k
    yc = y[:m].reshape(-1, k)
    base = np.arange(0, m, k)
    idx = np.unique(np.concatenate([base + np.argmin(yc, axis=1), base + np.argmax(yc, axis=1), np.arange(m, n)]))
    return x[idx], y[idx]


def plot_merger_history(details, mergers, units, outpath, final_id=None, params=None, summary=None, title=None,
                        output_dir=None):
    """Fig 27: the merger history of one black hole -- the target galaxy's when
    the caller passes it, else the most massive in ``blackhole_details``.

    :func:`bh_logs.progenitor_tree` walks ``blackhole_mergers`` back from it:
    every BH that merged into it, and into those, and so on.  Every
    ``blackhole_details`` row is drawn (long series thinned to their min/max
    envelope, so bursts survive); the BH itself in blue, its progenitors in grey.
    (a) mass, with each BH's first logged row (open circle, its seed) and each
    merger (star, on the survivor's track at the merger time; dotted from the swallowed BH's
    last row).  (b) L_bol = eps_r Mdot c^2 with the run's radiative efficiency.
    (c) Eddington ratio.  Rates are those the BH actually got (capped as the
    build caps, :func:`diagnostics._enforced_mdot`), the pre-cap demand faint
    behind.

    Builds with PROMOTE_UNRESOLVED_SEEDS_TO_BLACK_HOLES (the Aklant port): the
    log line is written before the early-growth boost, so for rows in a BH's
    early-growth phase (:func:`early_growth_phase`, fields from the snapshots
    in ``output_dir``) the rate is multiplied by
    EmbeddedBlackHoleAccretionFactorBoost (blackhole_mdot.cc:117), capped at
    EmbeddedBlackHoleEddingtonFactorBoost x BlackHoleEddingtonFactor x Eddington
    (l. 216-217), then so that one step does not take the BH past its cap mass
    (brahma_promotion.cc:55-66), with the step taken as the time to the BH's next
    log row.  The phase is shaded.  BRAHMA_DRAINGAS_CAP is not rebuilt.  With
    BH_VARIABLE_RADIATIVE_EFFICIENCY, L_bol uses each row's efficiency
    (:func:`variable_radiative_efficiency`) of the final rate."""
    from matplotlib.lines import Line2D

    from .diagnostics import _enforced_mdot
    from .units import CLIGHT, SEC_PER_YEAR, SOLAR_MASS

    if details["time"].size == 0:
        print("  [bh_population] blackhole_details empty -- skipping the merger history")
        return None
    present = set(bh_logs.unique_bh_ids(details).tolist())
    picked = "the target galaxy's BH"
    if final_id is None or int(final_id) not in present:
        picked = ("most massive in blackhole_details" if final_id is None
                  else "BH %s has no blackhole_details rows; the most massive instead" % final_id)
        final_id = bh_logs.most_massive_bh_id(details)
    final_id = int(final_id)
    events, ids = bh_logs.progenitor_tree(mergers, final_id)
    eps = units.eddington_efficiency
    xof = units.redshift if units.comoving else units.age_gyr
    blue, grey = PALETTE["blue"], PALETTE["grey"]

    cfg = (summary or {}).get("config") or {}
    eg = early_growth_settings(params, summary)
    eg_fields = early_growth_fields(output_dir, ids & present, units) if (eg and output_dir) else {}
    no_edd = io.has_option(cfg, "BH_NO_EDDINGTON_LIMIT")
    var_eps = io.has_option(cfg, "BH_VARIABLE_RADIATIVE_EFFICIENCY")
    eps0 = float(params.get("BlackHoleRadiativeEfficiency", np.nan)) if params else np.nan
    edd_factor_all = float(params.get("BlackHoleEddingtonFactor", 1.0)) if params else 1.0
    n_phase_rows, n_nofields = 0, 0

    fig, ax = plt.subplots(3, 1, figsize=(7.5, 10.0), sharex=True)
    last, track, n_missing, capped = {}, {}, 0, False
    for i in sorted(ids - {final_id}) + [final_id]:
        if i not in present:
            n_missing += 1
            continue
        main = i == final_id
        col, lw, zo, al = (blue, 1.0, 3, 1.0) if main else (grey, 0.6, 2, 0.7)
        s = bh_logs.select_bh(details, i)
        x = xof(s["time"])
        m = s["bh_mass"] * units.mass_to_msun
        raw = s["mdot"] * units.mdot_to_msun_per_yr
        phase = np.zeros(raw.size, dtype=bool)
        if eg:
            if i in eg_fields:
                phase = early_growth_phase(s["time"], s["bh_mass"], eg_fields[i], eg, units)
            else:
                n_nofields += 1
        if phase.any():
            raw = np.where(phase, raw * eg["acc_boost"], raw)          # blackhole_mdot.cc:117
        used, capped, _ = _enforced_mdot(raw, m, units, params, summary, grown=s.get("mdot_grown"))
        if phase.any():
            n_phase_rows += int(phase.sum())
            if not no_edd and units.eddington_efficiency is not None:   # boosted cap, l. 216-217
                cap_e = eg["edd_boost"] * edd_factor_all * units.eddington_rate_msun_per_yr(np.maximum(m, 1e-30))
                used = np.where(phase, np.minimum(raw, cap_e), used)
            if eg["cap_min_msun"] > 0.0 and np.isfinite(eg["eps0"]) and eg["eps0"] < 1.0:
                # one step may not take the BH past its cap mass (brahma_promotion.cc:55-66)
                age_yr = units.age_gyr(s["time"]) * 1e9
                dt = np.append(np.diff(age_yr), np.nan)
                room = (eg_fields[i]["BH_EarlyGrowthCapMass"] * units.mass_to_msun - m) / (1.0 - eg["eps0"])
                with np.errstate(divide="ignore", invalid="ignore"):
                    lim = np.where(dt > 0, np.maximum(room, 0.0) / dt, np.inf)
                used = np.where(phase, np.minimum(used, lim), used)
            for x0, x1 in _runs(x, phase):
                for a_ in ax:
                    a_.axvspan(x0, x1, color=PALETTE["orange"], alpha=0.15, lw=0, zorder=0)
        ax[0].plot(*_envelope(x, m), color=col, lw=lw, zorder=zo, alpha=al, rasterized=True)
        ax[0].plot(x[0], m[0], "o", mfc="none", mec=col, ms=4, zorder=zo)
        last[i] = (x[-1], m[-1])
        track[i] = (s["time"], m)
        for rate, fade, w_ in [(used, 1.0, lw)] + ([(raw, 0.25, 0.5 * lw)] if capped else []):
            if eps is not None:
                e_row = eps
                if var_eps and np.isfinite(eps0):                   # blackhole_mdot.cc:308-310
                    e_row = variable_radiative_efficiency(rate, units.eddington_rate_msun_per_yr(
                        np.maximum(m, 1e-30)), eps0)
                L = e_row * rate * (SOLAR_MASS / SEC_PER_YEAR) * CLIGHT ** 2
                ok = L > 0
                ax[1].plot(*_envelope(x[ok], L[ok]), color=col, lw=w_, alpha=al * fade, zorder=zo, rasterized=True)
            lam = units.eddington_ratio(rate, m)
            ok = np.isfinite(lam) & (lam > 0)
            ax[2].plot(*_envelope(x[ok], lam[ok]), color=col, lw=w_, alpha=al * fade, zorder=zo, rasterized=True)
    surv_bh_mass = bh_logs.merger_survivor_mass_is_bh_mass(cfg)
    n_unplaced = 0
    for tm, sv, sw, msv, _ in events:
        xm = xof(tm)
        if sv in track and track[sv][0].size:          # on the survivor's own track
            ym = float(np.exp(np.interp(tm, track[sv][0], np.log(track[sv][1]))))
        elif surv_bh_mass:                             # the logged survivor BH_Mass
            ym = msv * units.mass_to_msun
        else:                                          # logged value is P.Mass, not the BH mass
            n_unplaced += 1
            continue
        col = blue if sv == final_id else grey
        if sw in last:
            ax[0].plot([last[sw][0], xm], [last[sw][1], ym], ls=":", color=col, lw=0.7, zorder=2)
        ax[0].plot(xm, ym, "*", color=col, ms=7, mec="k", mew=0.3, zorder=4)

    ax[2].axhline(1.0, color="k", ls="--", lw=0.8)
    edd_factor = float(params.get("BlackHoleEddingtonFactor", 1.0)) if (capped and params and "mdot_grown" not in details) else None
    if edd_factor is not None and edd_factor != 1.0:
        ax[2].axhline(edd_factor, color=PALETTE["vermillion"], ls="--", lw=0.8)
    rate_note = "solid: actual (capped); faint: pre-cap demand" if capped else "no Eddington cap applied: raw rates"
    if capped and "mdot_grown" in details:
        rate_note = "solid: actual (from the mass growth); faint: logged, pre-cap"
    if units.eddington_efficiency is None:
        rate_note = "Eddington efficiency unknown: raw rates, no cap, no $\\lambda_{\\rm Edd}$"
    eps_note = ("%g" % eps) if eps is not None else "unknown (no BlackHoleRadiativeEfficiency): not drawn"
    if var_eps and eps is not None:
        eps_note = "variable per row ($\\epsilon_0$ = %g)" % eps0
    if n_phase_rows:
        edd_part = ("cap x%g Eddington and cap mass" % (eg["edd_boost"] * edd_factor_all)
                    if (units.eddington_efficiency is not None and not no_edd) else "cap mass")
        rate_note += "\nshaded: early growth, x%g rate, %s" % (eg["acc_boost"], edd_part)
    for a, lab, yl in ((ax[0], "(a) mass: BH %d (blue) and its progenitors (grey)" % final_id,
                        r"$M_{\rm BH}$ [M$_\odot$]"),
                       (ax[1], "(b) bolometric luminosity, $\\epsilon_r$ = %s\n%s" % (eps_note, rate_note),
                        r"$L_{\rm bol}=\epsilon_r \dot M c^2$ [erg s$^{-1}$]"),
                       (ax[2], "(c) Eddington ratio\n" + rate_note, r"$\dot M/\dot M_{\rm Edd}$")):
        a.set_yscale("log")
        a.set_ylabel(yl)
        label_panel(a, lab)
    ax[0].legend(handles=[Line2D([], [], color=blue, lw=1.0, label="BH %d" % final_id),
                          Line2D([], [], color=grey, lw=0.6, label="progenitors"),
                          Line2D([], [], ls="none", marker="o", mfc="none", mec="k", label="first logged row (seed)"),
                          Line2D([], [], ls="none", marker="*", color="k", label="merger"),
                          Line2D([], [], ls=":", color="k", label="swallowed BH to merger")],
                 fontsize=7, loc="best")
    if units.comoving:
        ax[2].set_xlabel("redshift")
        ax[2].invert_xaxis()
    else:
        ax[2].set_xlabel("time [Gyr]")
    ttl = "BH %d (%s): %d progenitor(s), %d merger(s)%s%s" % (
        final_id, picked, len(ids) - 1, len(events),
        ("; %d progenitor(s) without blackhole_details rows" % n_missing) if n_missing else "",
        ("\nearly growth: %d BH(s) not in any snapshot, shown unboosted" % n_nofields) if n_nofields else "")
    if n_unplaced:
        ttl += ("\n%d merger(s) not marked: survivor without blackhole_details rows; log gives its P.Mass, not BH_Mass"
                % n_unplaced)
    fig.suptitle("%s  %s" % (title or "", ttl), y=0.995, fontsize=9 if "\n" not in ttl else 8)
    fig.tight_layout()
    return savefig(fig, outpath)


# ---------------------------------------------------------------------------
# Early growth of promoted seeds (PROMOTE_UNRESOLVED_SEEDS_TO_BLACK_HOLES, the
# Aklant port): blackhole_details logs the rate before the boost, so fig 27
# rebuilds the phase and the boost the code applied after the log line.
# ---------------------------------------------------------------------------

#: snapshot fields that fix each BH's early-growth phase (module_brahma_bh.cc:196-216)
EARLY_GROWTH_FIELDS = ("BH_SeedFormationTime", "BH_SeedInitialStellarRemnantMass", "BH_EarlyGrowthRandomNumber",
                       "BH_EarlyGrowthCapMass")


def early_growth_settings(params, summary):
    """The run's early-growth parameters, or None when the build has no early
    growth (no PROMOTE_UNRESOLVED_SEEDS_TO_BLACK_HOLES, or EmbBHEarlyGrowthProb or
    EmbBHEarlyGrowthTimeMyr <= 0, which switch it off: brahma_promotion.cc:103).
    Defaults are those of module_brahma_bh.cc:53-60."""
    cfg = (summary or {}).get("config") or {}
    if not io.has_option(cfg, "PROMOTE_UNRESOLVED_SEEDS_TO_BLACK_HOLES") or not params:
        return None
    num = lambda k, d: float(params.get(k, d))
    s = dict(prob=num("EmbBHEarlyGrowthProb", 0.0), time_myr=num("EmbBHEarlyGrowthTimeMyr", 0.0),
             min_seed_msun=num("EmbBHEarlyGrowthMinSeedMassMsun", 0.0),
             cap_min_msun=num("EmbBHEarlyGrowthCapMinMassMsun", 0.0),
             acc_boost=num("EmbeddedBlackHoleAccretionFactorBoost", 1.0),
             edd_boost=num("EmbeddedBlackHoleEddingtonFactorBoost", 1.0),
             eps0=num("BlackHoleRadiativeEfficiency", np.nan))
    if s["prob"] <= 0.0 or s["time_myr"] <= 0.0:
        return None
    return s


def early_growth_fields(output_dir, ids, units=None):
    """{BH ID: dict of EARLY_GROWTH_FIELDS} from the last snapshot that still
    holds each BH (the fields are set at seeding and do not change).  BHs in no
    snapshot (swallowed before the first) are missing from the result."""
    want, found = {int(i) for i in ids}, {}
    for n in reversed(io.available_snapshots(output_dir)):
        if not want - set(found):
            break
        try:
            b = io.Snapshot(output_dir, n, units=units).part(io.PT_BH, ["ParticleIDs"] + list(EARLY_GROWTH_FIELDS),
                                                             cache=False)
        except Exception:
            continue
        if not b.get("count") or "ParticleIDs" not in b or any(f not in b for f in EARLY_GROWTH_FIELDS):
            continue
        pid = np.asarray(b["ParticleIDs"]).astype(np.int64)
        for k in np.flatnonzero(np.isin(pid, list(want - set(found)))):
            found[int(pid[k])] = {f: float(np.asarray(b[f])[k]) for f in EARLY_GROWTH_FIELDS}
    return found


def early_growth_phase(time, bh_mass_code, fields, settings, units):
    """Per logged row: is the BH in its early-growth phase?  The test of
    blackhole_in_embedded_seed_early_growth_phase (brahma_promotion.cc:101-138):
    seeded (formation time > 0), initial remnant >= EmbBHEarlyGrowthMinSeedMassMsun,
    eligible (random number < EmbBHEarlyGrowthProb), below its cap mass when the
    cap is on, and younger than EmbBHEarlyGrowthTimeMyr since seeding."""
    n = np.size(time)
    off = np.zeros(n, dtype=bool)
    if fields is None or settings is None:
        return off
    if fields["BH_SeedFormationTime"] <= 0.0:
        return off
    if fields["BH_SeedInitialStellarRemnantMass"] * units.mass_to_msun < settings["min_seed_msun"]:
        return off
    if not fields["BH_EarlyGrowthRandomNumber"] < settings["prob"]:
        return off
    ok = np.ones(n, dtype=bool)
    if settings["cap_min_msun"] > 0.0:
        ok &= np.asarray(bh_mass_code, dtype=np.float64) < fields["BH_EarlyGrowthCapMass"]
    age_myr = 1.0e3 * (units.age_gyr(time) - units.age_gyr(fields["BH_SeedFormationTime"]))
    return ok & (age_myr < settings["time_myr"])


def variable_radiative_efficiency(mdot, mdot_edd, eps0):
    """blackhole_variable_radiative_efficiency (blackhole_mdot.cc:834-856), with
    mdot_edd the 1/16 reference rate: ADAF below 0.01 Eddington, eps0 up to 1,
    photon-trapped slim disc above."""
    mdot = np.asarray(mdot, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(mdot_edd > 0, mdot / mdot_edd, 0.0)
        eps = np.where(x < 0.01, eps0 * 200.0 * x / (1.0 + 100.0 * x),
                       np.where(x <= 1.0, eps0, eps0 * (1.0 + np.log(np.maximum(x, 1.0))) / np.maximum(x, 1.0)))
    return np.where((mdot > 0) & (mdot_edd > 0), eps, eps0)


def mdot_from_growth(details, mergers, units, params=None, summary=None):
    """The rate each BH really accreted at [Msun/yr, one per details row], for
    builds with BH_NO_EDDINGTON_LIMIT; None for other builds or without the
    parameters.

    There the code caps the logged rate at the free-fall supply of the kernel
    gas (``blackhole_freefall_limit``), which the log does not hold.  But the
    log holds BH_Mass, which grows by (1 - eps) times the capped rate.  So the
    rows of each BH are cut into short blocks, and in each block the rate is
    limited by the one ceiling that reproduces the mass gained; rows below the
    ceiling keep the logged rate.  A block is just long enough that the printed
    digits (%g: 6 figures) of mass and time do not matter.  Mass gained in
    mergers is taken out first.

    Not for builds where the rate in use can exceed the logged one or is not
    built from it: PROMOTE_UNRESOLVED_SEEDS_TO_BLACK_HOLES (early-growth
    boost), BH_FLUX_ACCRETION, BH_EXACT_INTEGRATION."""
    cfg = (summary or {}).get("config") or {}
    if not io.has_option(cfg, "BH_NO_EDDINGTON_LIMIT") or not params or details["time"].size == 0:
        return None
    if any(io.has_option(cfg, o) for o in ("PROMOTE_UNRESOLVED_SEEDS_TO_BLACK_HOLES", "BH_FLUX_ACCRETION",
                                           "BH_EXACT_INTEGRATION")):
        return None
    eps0 = float(params.get("BlackHoleRadiativeEfficiency", np.nan))
    if not np.isfinite(eps0):
        return None
    var_eps = io.has_option(cfg, "BH_VARIABLE_RADIATIVE_EFFICIENCY") and units.eddington_efficiency is not None
    other = 1.0 - float(params.get("BHBipolarEfficiency", 0.0)) if io.has_option(cfg, "BH_BIPOLAR_FEEDBACK") else 1.0

    ids = np.asarray(details["id"]).astype(np.int64)
    mass = np.asarray(details["bh_mass"], dtype=np.float64)
    time = np.asarray(details["time"], dtype=np.float64)
    raw_all = np.asarray(details["mdot"], dtype=np.float64) * units.mdot_to_msun_per_yr
    out = raw_all.copy()
    order = np.lexsort((time, ids))
    cut = np.flatnonzero(np.diff(ids[order])) + 1
    rows = {int(ids[r[0]]): r for r in np.split(order, cut)}
    merged = {}
    if mergers is not None and np.size(mergers.get("time", [])):
        for tm, sv, sw, msw in zip(mergers["time"], mergers["id_survivor"], mergers["id_swallowed"], mergers["mass_swallowed"]):
            sw = int(sw)
            merged.setdefault(int(sv), {})[sw] = (tm, mass[rows[sw][-1]] if sw in rows else msw)

    def digit(v):                                     # size of the last printed figure (%g)
        return 10.0 ** (np.floor(np.log10(np.maximum(v, 1e-300))) - 5)

    for i, r in rows.items():
        if r.size < 3:
            continue
        ut, first, cnt = np.unique(time[r], return_index=True, return_counts=True)
        if ut.size < 2:
            continue
        age = units.age_gyr(ut) * 1e9
        # the code applies a rate over the step that has just ended; rows printed
        # with the same time share the step from the printed time before
        dt = np.repeat(np.append(0.0, np.diff(age)) / cnt, cnt)
        m = np.maximum.accumulate(mass[r])
        gain = np.append(np.diff(m), 0.0)
        for tm, msw in merged.get(i, {}).values():    # the swallowed mass sits in the largest step near the merger
            k = int(np.searchsorted(time[r], tm))
            a, b = max(0, k - 3), min(gain.size, k + 3)
            if b > a:
                j = a + int(np.argmax(gain[a:b]))
                gain[j] = max(gain[j] - msw, 0.0)
        raw, gain = raw_all[r], gain * units.mass_to_msun
        res_m, res_t = digit(m) * units.mass_to_msun, digit(ut)
        res_t = np.repeat(res_t, cnt)
        want = np.concatenate([[0.0], np.cumsum((1.0 - eps0) * other * raw * dt)])
        got = np.concatenate([[0.0], np.cumsum(gain)])
        n, s, blocks = r.size, 0, []
        while s < n:
            e = max(int(np.searchsorted(want, want[s] + 50.0 * res_m[s])),
                    int(np.searchsorted(time[r], time[r][s] + 20.0 * res_t[s])), s + 1)
            if e >= n:
                e = n
            blocks.append([s, e])
            s = e
        if len(blocks) > 1 and want[n] - want[blocks[-1][0]] < 50.0 * res_m[-1]:   # too little growth to measure
            blocks[-2][1] = n
            blocks.pop()
        keep = np.full(n, (1.0 - eps0) * other)
        used = raw.copy()
        for _ in range(4 if var_eps else 1):
            if var_eps:
                edd = units.eddington_rate_msun_per_yr(np.maximum(m * units.mass_to_msun, 1e-30))
                keep = (1.0 - variable_radiative_efficiency(used, edd, eps0)) * other
            for s, e in blocks:
                w = keep[s:e] * dt[s:e]
                dm = got[e] - got[s]
                if dm >= 0.95 * float(np.sum(w * raw[s:e])):       # not capped, within the printed digits
                    used[s:e] = raw[s:e]
                    continue
                o = np.argsort(raw[s:e])
                ro, wo = raw[s:e][o], w[o]
                below = np.concatenate([[0.0], np.cumsum(wo * ro)[:-1]])
                wleft = np.cumsum(wo[::-1])[::-1]
                full = below + wleft * ro                          # growth if the ceiling were at each row's rate
                j = min(int(np.searchsorted(full, dm)), ro.size - 1)
                c = (dm - below[j]) / wleft[j] if wleft[j] > 0 else ro[j]
                used[s:e] = np.minimum(raw[s:e], max(c, 0.0))
        out[r] = used
    return out


def _runs(x, mask):
    """(x_start, x_end) of each contiguous run of True in ``mask``."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return [(x[a], x[b - 1]) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]
