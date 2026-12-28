"""
Parsers for the ASCII logs this branch writes.

Every format below was read off the ``fprintf`` that produces it, not guessed.
Line numbers refer to arepo ``Arepo2-TMZ-newbh`` at ``0b41480f0b``.
The source line is quoted next to each parser so you can re-check it when the
code changes.

    blackholes.txt                    src/blackhole/blackhole.cc:227
    blackhole_details/blackhole_details_<task>.txt
                                      src/blackhole/blackhole_mdot.cc:431   (6 cols, default)
                                      src/blackhole/blackhole_mdot.cc:521   (8 cols, alpha disc)
                                      src/blackhole/blackhole_mdot.cc:637   (7 cols, torque)
                                      SMUGGLE_BH_TMZ_dev blackhole_mdot.cc:623-636
                                      (15 / 18 cols, OUTPUT_BLACKHOLE_KINEMATICS)
    blackhole_bipolar/blackhole_bipolar_<task>.txt
                                      src/blackhole/blackhole_mdot.cc:438
    blackhole_mergers/blackhole_mergers_<task>.txt
                                      src/blackhole/blackhole_mergers.cc:970/1101
    sfr.txt                           src/cooling_sfr/starformation.cc:700
    energy.txt                        src/logs/global.cc:92
    stdout                            src/blackhole/blackhole_bipolar_injection.cc:700/705

A note on the per-task files: AREPO writes one file *per MPI rank*, and a given
black hole migrates between ranks as the domain decomposition changes.  So you
must concatenate every rank's file and then group by ID -- reading only
``blackhole_details_0.txt`` gives you a ragged, misleading subset.  All the
readers here glob the whole directory by default.

Timing caveat: these logs are written on every *active* timestep of each black
hole, not on a global cadence.  Rows are therefore unevenly spaced in time and
denser for BHs on short timebins.  Any time-average must be weighted by dt --
:func:`bin_details_by_time` does this for you.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np

# ---------------------------------------------------------------------------
# Column layouts
# ---------------------------------------------------------------------------

#: blackholes.txt -- one row per global timestep, written by rank 0.
BLACKHOLES_COLS = [
    "time",  # All.Time (a for a comoving run)
    "n_bh",  # All.TotNumBHs
    "mass_bh",  # sum of BH_Mass, code units (subgrid mass)
    "mdot",  # sum of BH_Mdot, code units
    "mdot_msun_per_yr",  # the same, converted by the code itself
    "mass_real",  # sum of P[].Mass  (dynamical mass)
    "mdot_eddington",  # sum of Mdot/Mdot_Edd
]

#: blackhole_details, default (Bondi / freefall / ...) -- mdot.cc:453
DETAILS_COLS_DEFAULT = ["id", "time", "bh_mass", "mdot", "rho", "csnd"]

#: blackhole_details with BH_ALPHA_DISK_ACCRETION -- mdot.cc:556 (AREPO
#: 96552a745d, 2026-11-09 onwards).  11 columns.  Column 6 is the sound speed
#: of the *cold* gas, not the BH's own csnd, so it gets its own name; then
#: Omega, the Toomre Q, the cold-gas surface density, the cold-gas fraction
#: and the Bondi rate the disc rate is compared against.
DETAILS_COLS_ALPHA = ["id", "time", "bh_mass", "mdot", "rho", "c_cold", "omega", "toomre_q", "sigma_cold", "f_cold", "mdot_bondi"]

#: blackhole_details with BH_TORQUE_LIMITED_ACCRETION -- mdot.cc:672 (AREPO
#: 96552a745d onwards).  10 columns, no sound speed: f_disk, f_gas, then the
#: disc gas mass, disc stellar mass and total enclosed mass.
DETAILS_COLS_TORQUE = ["id", "time", "bh_mass", "mdot", "rho", "f_disk", "f_gas", "m_gas_disk", "m_star_disk", "m_tot"]

#: Older AREPO builds (before 96552a745d) wrote shorter logs; kept so those
#: runs still read.  Alpha: the default six columns plus Omega and Q (8).
#: Torque: f_disk and f_gas in place of csnd (7).
DETAILS_COLS_ALPHA_OLD = DETAILS_COLS_DEFAULT + ["omega", "toomre_q"]
DETAILS_COLS_TORQUE_OLD = ["id", "time", "bh_mass", "mdot", "rho", "f_disk", "f_gas"]

#: column count -> (layout, columns).  Every count is distinct, so the file
#: alone says which model wrote it.  The layout name stays 'alpha' / 'torque'
#: for both versions; the columns differ.
DETAILS_LAYOUTS = {
    6: ("default", DETAILS_COLS_DEFAULT),
    8: ("alpha", DETAILS_COLS_ALPHA_OLD),
    11: ("alpha", DETAILS_COLS_ALPHA),
    7: ("torque", DETAILS_COLS_TORQUE_OLD),
    10: ("torque", DETAILS_COLS_TORQUE),
}

#: blackhole_details with OUTPUT_BLACKHOLE_KINEMATICS -- SMUGGLE_BH_TMZ_dev
#: blackhole_mdot.cc:623-636 (Aklant's builds).  The default six columns, then
#: position, velocity and gravitational acceleration (15 columns); with
#: BH_DF_DISCRETE also the discrete dynamical-friction acceleration (18).  This
#: line is written only by blackhole_bondi_rate (Arepo2-TMZ-newbh
#: blackhole_mdot.cc:526-541), i.e. with BH_BONDI_DEFAULT / BH_BONDI_DENSITY, and
#: *instead of* the 6-column line; alpha-disc and torque builds never write it.
#: Its first six columns are the default layout.  (A Bondi run restarted with
#: the option switched has both 6- and 15/18-column rows; only the latter are
#: read -- known gap, audit finding 6, not handled.)
DETAILS_COLS_KIN = DETAILS_COLS_DEFAULT + ["x", "y", "z", "vx", "vy", "vz", "ax", "ay", "az"]
DETAILS_COLS_KIN_DF = DETAILS_COLS_KIN + ["df_ax", "df_ay", "df_az"]
DETAILS_KIN_LAYOUTS = {
    15: ("default", DETAILS_COLS_KIN),
    18: ("default", DETAILS_COLS_KIN_DF),
}

#: blackhole_bipolar -- mdot.cc:438
BIPOLAR_COLS = [
    "id",
    "time",
    "jx",
    "jy",
    "jz",  # angular momentum of the neighbour gas = jet axis
    "bipolar_sum",  # normalisation of the cone weight sum
    "cold_flag",  # 1 if ColdFraction > BHBipolarColdFraction
    "cold_disk",  # BH_BipolarColdDisk
    "cold_fraction",  # BH_BipolarColdFraction
]

#: blackhole_mergers -- blackhole_mergers.cc:1066-1073 / 1228-1235.  "mass_survivor"
#: is the survivor's *dynamical* mass P.Mass in default builds (``mass = in->Mass``)
#: but its BH_Mass with BRAHMA_SMUGGLE_BEHAVIOUR or RELATIVE_VELOCITY_CRITERION_FOR_MERGERS
#: (:func:`merger_survivor_mass_is_bh_mass`); "mass_swallowed" is BH_Mass in every build.
MERGER_COLS = ["task", "time", "id_survivor", "mass_survivor", "id_swallowed", "mass_swallowed"]

#: blackhole_mergers with RELATIVE_VELOCITY_CRITERION_FOR_MERGERS -- SMUGGLE_BH_TMZ_dev
#: blackhole_mergers.cc:1095/1263: the same six columns plus the pair's kinetic and
#: potential energy used by the velocity criterion (8 columns).  Six-column logs
#: get NaN in these two.
MERGER_COLS_RELVEL = MERGER_COLS + ["k_energy", "p_energy"]

#: sfr.txt -- starformation.cc:700
SFR_COLS = [
    "time",
    "total_sm",  # instantaneous stellar mass formed this step (code units)
    "sfr_code",  # total SFR in code units
    "sfr_msun_per_yr",  # the same, converted
    "mass_stars",  # total stellar mass on the fly
    "cum_mass_stars",  # cumulative stellar mass formed
]

#: energy.txt -- global.cc:92.  30 columns.
ENERGY_COLS = (
    ["time", "e_int", "e_pot", "e_kin"]
    + ["%s_type%d" % (k, t) for t in range(6) for k in ("e_int", "e_pot", "e_kin")]
    + ["mass_type%d" % t for t in range(6)]
    + ["e_injected", "e_mag"]
)


# ---------------------------------------------------------------------------
# Generic reading
# ---------------------------------------------------------------------------


def _read_numeric(path_or_paths, ncol_expected=None, id_prefix=None, skip_ncols=()):
    """Read whitespace-separated numbers, tolerating partially written lines.

    AREPO flushes but does not lock these files; a run that is still going, or
    that was killed, routinely leaves a truncated final line.  We therefore
    parse line by line and drop anything that does not have the right number of
    parseable floats, reporting how many were dropped.

    ``id_prefix`` strips a leading tag such as ``BH=`` from the first column.
    Lines with a column count in ``skip_ncols`` are another, known record type
    written to the same file; they are skipped without being counted as
    malformed.
    """
    paths = [path_or_paths] if isinstance(path_or_paths, str) else list(path_or_paths)
    rows, n_bad = [], 0
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if id_prefix and line.startswith(id_prefix):
                    line = line[len(id_prefix) :]
                parts = line.split()
                if len(parts) in skip_ncols:
                    continue
                if ncol_expected is not None and len(parts) != ncol_expected:
                    n_bad += 1
                    continue
                try:
                    rows.append([float(x) for x in parts])
                except ValueError:
                    n_bad += 1
    if n_bad:
        print("  [bh_logs] dropped %d malformed line(s) from %d file(s)" % (n_bad, len(paths)))
    if not rows:
        return np.zeros((0, ncol_expected or 0))
    return np.asarray(rows, dtype=np.float64)


def _as_dict(arr, cols):
    return {c: arr[:, i] for i, c in enumerate(cols)} if arr.size else {c: np.zeros(0) for c in cols}


def _sort_by_time(d, key="time"):
    if d[key].size == 0:
        return d
    o = np.argsort(d[key], kind="stable")
    return {k: (v[o] if isinstance(v, np.ndarray) and v.shape[:1] == o.shape else v) for k, v in d.items()}


# ---------------------------------------------------------------------------
# blackholes.txt
# ---------------------------------------------------------------------------


def read_blackholes_txt(output_dir):
    """Global BH summary, one row per global step.  See BLACKHOLES_COLS."""
    path = os.path.join(output_dir, "blackholes.txt")
    arr = _read_numeric(path, ncol_expected=len(BLACKHOLES_COLS))
    d = _as_dict(arr, BLACKHOLES_COLS)
    return _sort_by_time(d)


# ---------------------------------------------------------------------------
# blackhole_details
# ---------------------------------------------------------------------------


def _all_numbers(tokens):
    """True if every token parses as a float."""
    try:
        for t in tokens:
            float(t)
    except ValueError:
        return False
    return True


def detect_details_layout(output_dir, max_lines=2000):
    """Return ('default'|'alpha'|'torque', columns) by counting columns.

    See DETAILS_LAYOUTS: default 6, alpha 11 (8 before AREPO 96552a745d),
    torque 10 (7 before); and DETAILS_KIN_LAYOUTS: 15 / 18 with
    OUTPUT_BLACKHOLE_KINEMATICS.  The counts are all different, so the layout is
    unambiguous from the file alone -- no need to know which Config.sh
    options were on.

    The first ``max_lines`` complete BH lines are scanned: an alpha / torque
    line anywhere wins; otherwise the kinematics layout; otherwise the default.
    (Only Bondi builds write the kinematics line, in place of the 6-column one,
    so in practice one layout is present.)
    """
    files = sorted(glob.glob(os.path.join(output_dir, "blackhole_details", "blackhole_details_*.txt")))
    seen, unknown, n_read = set(), None, 0
    for p in files:
        with open(p, "r", errors="replace") as fh:
            for line in fh:
                # A line without its newline is the cut-off end of a file that is
                # still being written; a cut 18-column line can have 10 or 11
                # columns and pass for a torque / alpha line, so it is not counted.
                if not line.startswith("BH=") or not line.endswith("\n"):
                    continue
                # After a restart AREPO appends to a cut-off line, giving one
                # merged line ("... 3e-BH=1001 0.0552 ...") of any length; counting
                # it would pick the wrong layout and drop every real row.  Only
                # lines that are all numbers after "BH=<id>" are counted.
                tok = line.split()
                if not _all_numbers(tok[1:]):
                    continue
                n = len(tok)
                if n in DETAILS_LAYOUTS and n != len(DETAILS_COLS_DEFAULT):
                    return DETAILS_LAYOUTS[n]  # alpha / torque model line
                if n in DETAILS_LAYOUTS or n in DETAILS_KIN_LAYOUTS:
                    seen.add(n)
                elif unknown is None:
                    unknown = (n, p)
                n_read += 1
                if n_read >= max_lines:
                    break
        if n_read >= max_lines:
            break
    for n in sorted(DETAILS_KIN_LAYOUTS, reverse=True):
        if n in seen:
            return DETAILS_KIN_LAYOUTS[n]
    if seen:
        return DETAILS_LAYOUTS[len(DETAILS_COLS_DEFAULT)]
    if unknown is not None:
        known = sorted(list(DETAILS_LAYOUTS) + list(DETAILS_KIN_LAYOUTS))
        raise ValueError(
            "unexpected blackhole_details column count: %d (known: %s) in %s"
            % (unknown[0], ", ".join(str(k) for k in known), unknown[1])
        )
    return "default", DETAILS_COLS_DEFAULT


def read_bh_details(output_dir, layout=None):
    """Concatenate every rank's ``blackhole_details_*.txt``.

    Returns a dict of arrays with the columns for the detected layout, sorted
    by (id, time).  ``layout`` may be forced to 'default' / 'alpha' / 'torque';
    a forced 'alpha' / 'torque' means the current (11 / 10 column) logs.
    """
    if layout is None:
        layout, cols = detect_details_layout(output_dir)
    else:
        cols = {"default": DETAILS_COLS_DEFAULT, "alpha": DETAILS_COLS_ALPHA, "torque": DETAILS_COLS_TORQUE}[layout]

    files = sorted(glob.glob(os.path.join(output_dir, "blackhole_details", "blackhole_details_*.txt")))
    # 15/18-column kinematics lines are a known record of Bondi builds, never of
    # alpha / torque ones (see DETAILS_COLS_KIN); skipping them in an alpha /
    # torque read only keeps the malformed-line count honest.
    skip = set(DETAILS_KIN_LAYOUTS) - {len(cols)}
    arr = _read_numeric(files, ncol_expected=len(cols), id_prefix="BH=", skip_ncols=skip)
    d = _as_dict(arr, cols)
    d["_layout"] = layout
    if d["time"].size:
        o = np.lexsort((d["time"], d["id"]))
        for k in cols:
            d[k] = d[k][o]
    return d


def read_bh_bipolar(output_dir):
    """Concatenate every rank's ``blackhole_bipolar_*.txt``.

    Only written when BH_BIPOLAR_FEEDBACK is compiled in.  Adds two derived
    fields: ``j_mag`` (|J| of the neighbour gas) and ``jhat`` (unit axis).
    """
    files = sorted(glob.glob(os.path.join(output_dir, "blackhole_bipolar", "blackhole_bipolar_*.txt")))
    arr = _read_numeric(files, ncol_expected=len(BIPOLAR_COLS), id_prefix="BH=")
    d = _as_dict(arr, BIPOLAR_COLS)
    if d["time"].size:
        o = np.lexsort((d["time"], d["id"]))
        for k in BIPOLAR_COLS:
            d[k] = d[k][o]
        j = np.stack([d["jx"], d["jy"], d["jz"]], axis=1)
        mag = np.linalg.norm(j, axis=1)
        d["j_mag"] = mag
        with np.errstate(invalid="ignore", divide="ignore"):
            d["jhat"] = np.where(mag[:, None] > 0, j / mag[:, None], 0.0)
    else:
        d["j_mag"] = np.zeros(0)
        d["jhat"] = np.zeros((0, 3))
    return d


def read_bh_mergers(output_dir):
    """Concatenate every rank's ``blackhole_mergers_*.txt``.

    Historical note: before the 2026-09-08 fix, the tree-walk branch of
    mergers.cc wrote its columns without separators ("...123450.001..."), so
    those rows are unparseable and are reported as malformed.  Logs written
    after the fix parse cleanly.

    Reads both the 6-column log and the 8-column one of
    RELATIVE_VELOCITY_CRITERION_FOR_MERGERS (MERGER_COLS_RELVEL); the two energy
    columns are always present, NaN for 6-column rows.
    """
    files = sorted(glob.glob(os.path.join(output_dir, "blackhole_mergers", "blackhole_mergers_*.txt")))
    n6, n8 = len(MERGER_COLS), len(MERGER_COLS_RELVEL)
    a6 = _read_numeric(files, ncol_expected=n6, skip_ncols=(n8,))
    a8 = _read_numeric(files, ncol_expected=n8, skip_ncols=(n6,))
    if a6.size and a8.size:
        a6 = np.hstack([a6, np.full((len(a6), n8 - n6), np.nan)])
        arr = np.vstack([a6, a8])
    else:
        arr = a8 if a8.size else a6
    cols = MERGER_COLS_RELVEL if (a8.size or not a6.size) else MERGER_COLS
    d = _as_dict(arr if arr.size else np.zeros((0, n8)), cols)
    for c in MERGER_COLS_RELVEL[n6:]:
        d.setdefault(c, np.full(d["time"].size, np.nan))
    return _sort_by_time(d)


# ---------------------------------------------------------------------------
# Per-BH views
# ---------------------------------------------------------------------------


def unique_bh_ids(details):
    return np.unique(details["id"]).astype(np.int64) if details["id"].size else np.zeros(0, dtype=np.int64)


def select_bh(details, bh_id):
    """Rows of one black hole, in time order."""
    m = details["id"] == bh_id
    return {k: (v[m] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == m.size else v) for k, v in details.items()}


def drop_bhs(table, ids, id_keys=("id",)):
    """Rows of a per-BH log without the black holes in ``ids``.  ``id_keys``
    names the ID columns; a row goes if any of them is in ``ids`` (for the
    mergers log: ``("id_survivor", "id_swallowed")``)."""
    if not ids or table is None:
        return table
    keys = [k for k in id_keys if k in table and np.size(table[k])]
    if not keys:
        return table
    ids = np.fromiter(ids, dtype=np.int64)
    drop = np.zeros(np.size(table[keys[0]]), dtype=bool)
    for k in keys:
        drop |= np.isin(np.asarray(table[k]).astype(np.int64), ids)
    keep = ~drop
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == keep.size else v)
            for k, v in table.items()}


def merger_survivor_mass_is_bh_mass(config):
    """True if this build logs the survivor's BH_Mass in ``mass_survivor``;
    False if it logs the dynamical mass P.Mass (default builds)."""
    cfg = config or {}
    return any(o in cfg for o in ("BRAHMA_SMUGGLE_BEHAVIOUR", "RELATIVE_VELOCITY_CRITERION_FOR_MERGERS"))


def progenitor_tree(mergers, final_id):
    """Every merger that built ``final_id``: walk ``blackhole_mergers`` back from
    it (survivor <- swallowed), then from each swallowed BH, and so on.

    Returns ``(events, ids)``: events as a list of ``(time, id_survivor,
    id_swallowed, mass_survivor, mass_swallowed)`` in time order (each pair once;
    masses in code units, as logged -- see MERGER_COLS for what mass_survivor is), and the set of IDs in the tree including
    ``final_id``.  A swallowed BH no longer exists, so its own mergers are all
    earlier; ``visited`` guards against a log that repeats an ID."""
    final_id = int(final_id)
    ids, events, seen = {final_id}, [], set()
    if mergers is None or np.size(mergers.get("time", [])) == 0:
        return events, ids
    surv = np.asarray(mergers["id_survivor"]).astype(np.int64)
    swal = np.asarray(mergers["id_swallowed"]).astype(np.int64)
    queue = [final_id]
    while queue:
        cur = queue.pop()
        for k in np.where(surv == cur)[0]:
            pair = (int(surv[k]), int(swal[k]))
            if pair in seen:
                continue
            seen.add(pair)
            events.append((float(mergers["time"][k]), pair[0], pair[1],
                           float(mergers["mass_survivor"][k]), float(mergers["mass_swallowed"][k])))
            if pair[1] not in ids:
                ids.add(pair[1])
                queue.append(pair[1])
    events.sort()
    return events, ids


def most_massive_bh_id(details):
    """ID of the black hole that reaches the largest ``BH_Mass``."""
    ids = unique_bh_ids(details)
    if ids.size == 0:
        return None
    peak = [details["bh_mass"][details["id"] == i].max() for i in ids]
    return int(ids[int(np.argmax(peak))])


def bin_details_by_time(details, bins, fields=("mdot",), weight_by_dt=True):
    """Average per-BH detail rows onto a regular time grid.

    Detail rows are written on each BH's own timestep, so a plain mean
    over-weights black holes on short timebins.  With ``weight_by_dt`` the
    weight of each row is the gap to the next row *of the same black hole*,
    which is the right thing for a duty-cycle-style average.

    Returns ``{'time': centres, field: values, 'count': n_rows_per_bin}``.
    """
    bins = np.asarray(bins, dtype=np.float64)
    centres = 0.5 * (bins[1:] + bins[:-1])
    out = {"time": centres, "count": np.zeros(centres.size)}
    if details["time"].size == 0:
        for f in fields:
            out[f] = np.full(centres.size, np.nan)
        return out

    t = details["time"]
    if weight_by_dt:
        w = np.ones_like(t)
        for i in unique_bh_ids(details):
            m = np.where(details["id"] == i)[0]
            tm = t[m]
            dt = np.diff(tm)
            # Last row of each BH inherits the previous gap.
            w[m] = np.append(dt, dt[-1] if dt.size else 1.0)
        w = np.maximum(w, 0.0)
    else:
        w = np.ones_like(t)

    idx = np.digitize(t, bins) - 1
    ok = (idx >= 0) & (idx < centres.size)
    out["count"] = np.bincount(idx[ok], minlength=centres.size).astype(float)
    wsum = np.bincount(idx[ok], weights=w[ok], minlength=centres.size)
    for f in fields:
        v = details[f]
        num = np.bincount(idx[ok], weights=(w * v)[ok], minlength=centres.size)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f] = np.where(wsum > 0, num / wsum, np.nan)
    return out


# ---------------------------------------------------------------------------
# sfr.txt / energy.txt
# ---------------------------------------------------------------------------


def read_sfr_txt(output_dir):
    path = os.path.join(output_dir, "sfr.txt")
    arr = _read_numeric(path, ncol_expected=len(SFR_COLS))
    return _sort_by_time(_as_dict(arr, SFR_COLS))


def read_energy_txt(output_dir):
    path = os.path.join(output_dir, "energy.txt")
    arr = _read_numeric(path, ncol_expected=len(ENERGY_COLS))
    if arr.size == 0:  # some builds omit the magnetic column
        arr = _read_numeric(path, ncol_expected=len(ENERGY_COLS) - 1)
        if arr.size:
            return _sort_by_time(_as_dict(arr, ENERGY_COLS[:-1]))
    return _sort_by_time(_as_dict(arr, ENERGY_COLS))


def agn_energy_sources(hist, logs, units):
    """Cumulative AGN feedback energy of the whole box, from the best source the
    build provides.  Everything is a box total, like ``blackholes.txt``.

    Where the energy is recorded depends on the build (checked against the C++):

      * LOCAL_INJECTION_BLACK_HOLES + LOCAL_INJECTION_BH_LEDGER -- the per-step
        ledger (local_injection.cc:926) has every channel, both what left the
        reservoirs ("released") and what reached the gas ("deposited", after the
        5e9 K ceiling and the kick velocity cap).  The complete record.
      * BH_BIPOLAR_INJECTION_* without local injection -- the stdout counters
        (cone pass) give the collimated channels; the isotropic channel, if
        BH_THERMALFEEDBACK is on, is in the snapshots' BH_CumEgyInjection_QM.
      * otherwise -- BH_CumEgyInjection_QM (+ _RM) summed over **all** BHs in
        each snapshot (``hist['bh_cum_egy_all_code']``).

    BH_CumEgyInjection_QM is incremented only by the isotropic channel
    (blackhole_mdot.cc:250, under BH_THERMALFEEDBACK); the bipolar channels never
    reach a snapshot field.  energy.txt's ``e_injected`` is All.EgyInjection, a
    mesh-refinement bookkeeping term unrelated to AGN feedback.

    Returns a dict:
      ``released``   ``(t_gyr, e_erg, label)`` or None
      ``deposited``  ``(t_gyr, e_erg, label)`` or None (ledger only)
      ``components`` list of ``(label, t_gyr, e_erg)``, per channel where known
      ``source``     short name of the source used
    """
    out = {"released": None, "deposited": None, "components": [], "source": None}
    E = units.energy_to_erg
    led = (logs or {}).get("ledger") or {}
    inj = (logs or {}).get("injection") or {}

    snap_t = snap_e = None
    if hist is not None and "bh_cum_egy_all_code" in hist and np.isfinite(hist["bh_cum_egy_all_code"]).any():
        ok = np.isfinite(hist["bh_cum_egy_all_code"])
        snap_t, snap_e = hist["age_gyr"][ok], hist["bh_cum_egy_all_code"][ok] * E

    if np.size(led.get("time", [])):
        t = units.age_gyr(led["time"])
        parts = [(name, np.cumsum(np.nan_to_num(led[k])) * E)
                 for name, k in (("isotropic", "drained_iso"), ("collimated thermal", "drained_coll"),
                                 ("kinetic", "drained_kin"))]
        out["components"] = [("%s (ledger)" % n, t, e) for n, e in parts if e[-1] > 0]
        out["released"] = (t, sum(e for _, e in parts), "released (LOCAL_INJECTION BH LEDGER)")
        out["deposited"] = (t, np.cumsum(np.nan_to_num(led["therm_applied"]) + np.nan_to_num(led["kin_applied"])) * E,
                            "deposited in the gas (ledger)")
        out["source"] = "ledger"
        return out

    if np.size(inj.get("time", [])):
        t = units.age_gyr(inj["time"])
        coll = np.cumsum(np.nan_to_num(inj["thermal"]) + np.nan_to_num(inj["kinetic"])) * E
        out["components"].append(("collimated (stdout counters)", t, coll))
        total, label = coll, "released (stdout counters"
        if snap_t is not None and snap_e[-1] > 0:
            iso = np.interp(t, snap_t, snap_e, left=0.0)
            out["components"].append(("isotropic (BH_CumEgyInjection_QM, all BHs)", snap_t, snap_e))
            total, label = coll + iso, label + " + BH_CumEgyInjection_QM"
        out["released"] = (t, total, label + ")")
        out["source"] = "counters"
        return out

    if snap_t is not None:
        out["released"] = (snap_t, snap_e, "released (BH_CumEgyInjection_QM/RM, all BHs)")
        out["components"].append(("isotropic (BH_CumEgyInjection_QM, all BHs)", snap_t, snap_e))
        out["source"] = "snapshots"
    return out


def expected_agn_energy(t_gyr, blackholes, params, config, units):
    """What the parameters predict for the cumulative released energy.

    Integrates Mdot c^2 from ``blackholes.txt`` (box total) and multiplies by
    eps_r times each channel's coupling efficiency, as blackhole_mdot.cc fills
    the reservoirs:

      * isotropic (BH_THERMALFEEDBACK[_ACC]):  eps_f   = BlackHoleFeedbackFactor
      * collimated thermal / kinetic:          eps_th  = BHBipolarInjThermalEfficiency,
                                               eps_kin = BHBipolarInjKineticEfficiency
        With BH_BIPOLAR_INJECTION_MODE_SWITCH each BH-step feeds one of the two,
        so the prediction is a band between them; without, both are fed.

    No defaults: a missing parameter means no prediction (None), never a guessed
    one.  With BH_VARIABLE_RADIATIVE_EFFICIENCY eps_r varies per step and the
    prediction uses BlackHoleRadiativeEfficiency, so it is only indicative.

    Returns ``{'lo': e_erg, 'hi': e_erg, 'label': str, 'note': str}`` on the
    ``t_gyr`` grid, or None.
    """
    from .units import CLIGHT, SEC_PER_YEAR, SOLAR_MASS

    params, cfg = params or {}, set(config or ())
    if not np.size(blackholes.get("time", [])) or "BlackHoleRadiativeEfficiency" not in params:
        return None
    eps_r = float(params["BlackHoleRadiativeEfficiency"])

    lo = hi = 0.0
    parts = []
    if {"BH_THERMALFEEDBACK", "BH_THERMALFEEDBACK_ACC"} & cfg:
        if "BlackHoleFeedbackFactor" not in params:
            return None
        lo = hi = float(params["BlackHoleFeedbackFactor"])
        parts.append("eps_f")
    eff = []
    for opt, key in (("BH_BIPOLAR_INJECTION_THERMAL", "BHBipolarInjThermalEfficiency"),
                     ("BH_BIPOLAR_INJECTION_KINETIC", "BHBipolarInjKineticEfficiency")):
        if opt in cfg:
            if key not in params:
                return None
            eff.append(float(params[key]))
    if eff:
        if "BH_BIPOLAR_INJECTION_MODE_SWITCH" in cfg:
            lo, hi = lo + min(eff), hi + max(eff)
            parts.append("eps_th or eps_kin")
        else:
            lo, hi = lo + sum(eff), hi + sum(eff)
            parts.append("eps_th + eps_kin")
    if not parts:
        return None

    tb = units.age_gyr(blackholes["time"])
    rate = blackholes["mdot_msun_per_yr"]
    acc = np.zeros_like(tb)
    acc[1:] = np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(tb) * 1.0e9)       # Msun accreted
    e_acc = np.interp(t_gyr, tb, acc) * SOLAR_MASS * CLIGHT ** 2                   # erg
    note = "eps_r = %g%s" % (eps_r, " (variable: indicative)" if "BH_VARIABLE_RADIATIVE_EFFICIENCY" in cfg else "")
    return {"lo": lo * eps_r * e_acc, "hi": hi * eps_r * e_acc,
            "label": r"expected: (%s) $\epsilon_r\int\dot M c^2 dt$" % " + ".join(parts), "note": note}


def agn_cumulative_energy(hist, inj, units):
    """Backward-compatible wrapper: ``(t_gyr, e_erg, label)`` of the released energy, or
    ``(None, None, None)``.  Prefer :func:`agn_energy_sources`, which also reads the ledger."""
    r = agn_energy_sources(hist, {"injection": inj}, units)["released"]
    return r if r is not None else (None, None, None)


# ---------------------------------------------------------------------------
# BH_BIPOLAR_INJECTION stdout diagnostics
# ---------------------------------------------------------------------------

#: Matches both the MODE_SWITCH and the plain variant of the per-step summary
#: printed at the end of blackhole_bipolar_injection.cc.  The one-sided part is
#: optional: older code did not print it.
_BIPOLAR_RX = re.compile(
    r"BH_BIPOLAR_INJECTION:\s*injected thermal\s*=\s*(?P<thermal>[-+0-9.eEnaif]+),\s*"
    r"kinetic\s*=\s*(?P<kinetic>[-+0-9.eEnaif]+)\s*\(code units\);\s*"
    r"(?:mode split \(thermal/kinetic\)\s*=\s*(?P<n_thermal>\d+)/(?P<n_kinetic>\d+);\s*)?"
    r"no-axis\s*=\s*(?P<no_axis>\d+),\s*"
    r"cold-disk fallback\s*=\s*(?P<cold_fallback>\d+),\s*"
    r"empty cone\s*=\s*(?P<empty_cone>\d+),\s*"
    r"(?:one-sided\s*=\s*(?P<one_sided>\d+)\s*\(kinetic discarded\s+(?P<kin_discarded>[-+0-9.eEnaif]+)\),\s*)?"
    r"clipped cells\s*=\s*(?P<clipped>\d+);\s*"
    r"took\s*(?P<seconds>[-+0-9.eE]+)\s*sec"
)

#: AREPO prints "Sync-Point <n>, Time: <t>, Redshift: <z>, ..." before each step,
#: which is how we attach a time to each injection summary.
_SYNC_RX = re.compile(r"Sync-Point\s+(\d+),\s*Time:\s*([-+0-9.eE]+)(?:,\s*Redshift:\s*([-+0-9.eE]+))?")


#: LOCAL_INJECTION_BH_LEDGER, printed once per step by rank 0 after the BH deposit
#: (local_injection.cc:926), MPI-reduced over all BHs:
#:   drained iso/coll/kin   energy taken out of the isotropic, collimated-thermal
#:                          and kinetic reservoirs this step
#:   thermal asked/applied  thermal energy the faces asked for / that reached the
#:                          gas after the 5e9 K ceiling
#:   kinetic asked/applied  kinetic energy asked for / applied after BHBipolarInjMaxVel
#:   |sum dp|/sum|dp|       net momentum of the kicks over their total (0 = balanced)
#: All energies in code units.
LEDGER_COLS = ["drained_iso", "drained_coll", "drained_kin", "therm_asked", "therm_applied",
               "kin_asked", "kin_applied", "dp_ratio"]
_NUM = r"([-+0-9.eEnaif]+)"
_LEDGER_RX = re.compile(
    r"LOCAL_INJECTION BH LEDGER:\s*drained iso\s+%s\s+coll\s+%s\s+kin\s+%s\s*\|\s*"
    r"thermal asked\s+%s\s+applied\s+%s\s*\|\s*kinetic asked\s+%s\s+applied\s+%s\s*\|\s*"
    r"\|sum dp\|/sum\|dp\|\s+%s" % ((_NUM,) * 8)
)


def scan_stdout(logfiles):
    """Read the run's stdout once and return both per-step BH records.

    Returns ``{'injection': ..., 'ledger': ...}``:

      * ``injection`` -- the BH_BIPOLAR_INJECTION counters printed by the cone
        pass (blackhole_bipolar_injection.cc:700/705): keys ``time``, ``sync``,
        ``thermal``, ``kinetic``, ``n_thermal``, ``n_kinetic``, ``no_axis``,
        ``cold_fallback``, ``empty_cone``, ``one_sided``, ``kin_discarded``,
        ``clipped``, ``seconds`` (``n_thermal``/``n_kinetic`` NaN without
        MODE_SWITCH; ``one_sided``/``kin_discarded`` NaN for older code);
        ``kinetic`` is what was injected, the discarded part is not in it;
      * ``ledger`` -- the LOCAL_INJECTION BH LEDGER lines: ``time``, ``sync`` and
        :data:`LEDGER_COLS`.

    Each row gets the time of the preceding ``Sync-Point``.  ``logfiles`` may be
    one path or a list -- a long run is a restart chain with one stdout per
    job, so pass all of them (what :func:`find_stdout` returns).

    Which of the two a run has depends on its build: the counters only without
    LOCAL_INJECTION_BLACK_HOLES; the ledger only with it and
    LOCAL_INJECTION_BH_LEDGER.  Silence is the dangerous failure mode -- a BH that
    holds energy but never deposits it looks, in every other output, like a
    quiet BH -- so what was and was not found is always printed.
    """
    inj_keys = ["thermal", "kinetic", "n_thermal", "n_kinetic", "no_axis", "cold_fallback", "empty_cone",
                "one_sided", "kin_discarded", "clipped", "seconds"]
    inj = {k: [] for k in ["time", "sync"] + inj_keys}
    led = {k: [] for k in ["time", "sync"] + LEDGER_COLS}

    if logfiles is None:
        paths = []
    elif isinstance(logfiles, str):
        paths = [logfiles]
    else:
        paths = list(logfiles)
    paths = [p for p in paths if p and os.path.exists(p)]

    def arrays(rec):
        return {k: np.asarray(v, dtype=np.float64) for k, v in rec.items()}

    if not paths:
        print("  [bh_logs] no stdout log found -- injection counters and energy ledger unavailable")
        return {"injection": arrays(inj), "ledger": arrays(led)}

    # Count the raw markers separately from the parsed rows.  If a marker is
    # present but nothing parses, the regex is out of date with the code -- a
    # completely different problem from the module never having printed.
    n_marker, n_sync, n_start, n_axis_only, n_led_marker = 0, 0, 0, 0, 0

    for path in paths:
        cur_time, cur_sync = np.nan, -1
        with open(path, "r", errors="replace") as fh:
            for line in fh:
                m_sync = _SYNC_RX.search(line)
                if m_sync:
                    n_sync += 1
                    cur_sync = int(m_sync.group(1))
                    cur_time = float(m_sync.group(2))
                    continue
                if "LOCAL_INJECTION BH LEDGER" in line:
                    n_led_marker += 1
                    m = _LEDGER_RX.search(line)
                    if m:
                        led["time"].append(cur_time)
                        led["sync"].append(cur_sync)
                        for k, v in zip(LEDGER_COLS, m.groups()):
                            led[k].append(float(v))
                    continue
                if "BH_BIPOLAR_INJECTION" not in line:
                    continue
                if "Start collimated feedback injection" in line:
                    n_start += 1
                    continue
                if "axis only (deposition handed to LOCAL_INJECTION_BLACK_HOLES)" in line:
                    n_axis_only += 1
                    continue
                if "injected thermal" in line:
                    n_marker += 1
                m = _BIPOLAR_RX.search(line)
                if not m:
                    continue
                g = m.groupdict()
                inj["time"].append(cur_time)
                inj["sync"].append(cur_sync)
                for k in inj_keys:
                    v = g.get(k)
                    inj[k].append(np.nan if v is None else float(v))

    out = {"injection": arrays(inj), "ledger": arrays(led)}
    n_parsed, n_led = out["injection"]["time"].size, out["ledger"]["time"].size

    print("  [bh_logs] stdout: %d file(s), %d Sync-Point lines, %d injection calls, %d counter summaries "
          "(%d parsed), %d ledger lines (%d parsed)"
          % (len(paths), n_sync, n_start, n_marker, n_parsed, n_led_marker, n_led))
    if n_marker and not n_parsed:
        print("  [bh_logs] WARNING: the counter line is present but did not parse -- the format in")
        print("            blackhole_bipolar_injection.cc has changed; update _BIPOLAR_RX.")
    if n_led_marker and not n_led:
        print("  [bh_logs] WARNING: the ledger line is present but did not parse -- the format in")
        print("            local_injection.cc has changed; update _LEDGER_RX.")
    if n_axis_only and not n_marker:
        print("  [bh_logs] LOCAL_INJECTION_BLACK_HOLES build (%d 'axis only' steps): no injection counters exist"
              % n_axis_only)
        print("            by design; %s" % ("the deposit is in the %d ledger lines." % n_led if n_led else
              "and no ledger either -- build with LOCAL_INJECTION_BH_LEDGER to record the deposit."))
    elif not n_marker and not n_led and n_sync:
        print("  [bh_logs] note: the run printed Sync-Points but neither injection counters nor a ledger --")
        print("            expected for isotropic kernel feedback; otherwise check that the stdout of the")
        print("            segment where the BHs were active is among these files.")
    return out


def parse_bipolar_stdout(logfiles):
    """The injection counters only (see :func:`scan_stdout`)."""
    return scan_stdout(logfiles)["injection"]


def find_stdout(run_dir, all_files=True):
    """Find the run's stdout file(s).

    Returns a list (newest last) when ``all_files``, else a single best guess.
    A cluster run is normally a restart chain with one file per job, and the
    injection counters for the epoch you care about may be in any of them, so
    the default is to hand every plausible file to the parser.
    """
    pats = ["*.out", "*.log", "slurm-*.out", "stdout*", "log*", "OUTPUT*"]
    hits = []
    for d in (run_dir, os.path.join(run_dir, "output"), os.path.join(run_dir, "logs")):
        for p in pats:
            hits += glob.glob(os.path.join(d, p))
    hits = sorted({h for h in hits if os.path.isfile(h)})
    if not hits:
        return [] if all_files else None

    # Keep only files that look like AREPO stdout, so a stray note.log or a
    # job script's own log does not get scanned.
    marked = []
    for h in hits:
        try:
            with open(h, "r", errors="replace") as fh:
                head = fh.read(2_000_000)
            if "BH_BIPOLAR_INJECTION" in head or "Sync-Point" in head:
                marked.append(h)
        except OSError:
            pass
    pool = marked or hits
    if not all_files:
        return max(pool, key=os.path.getsize)
    return sorted(pool, key=os.path.getmtime)
