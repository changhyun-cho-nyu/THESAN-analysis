# THESAN-analysis

**One command that turns an AREPO run into a folder of diagnostic figures**, with a
focus on the galaxy, its black holes and their feedback.

`thesan_tmz` is written for runs of the AREPO2 branch `Arepo2-TMZ-newbh` (THESAN-Zoom
physics with the new black-hole modules: Bondi / α-disk / torque-limited accretion,
collimated thermal and kinetic feedback, local Voronoi injection). Generic AREPO
analysis tools do not read these outputs; this package does. It also works on runs
without those modules: anything a run did not write is skipped, with a note saying why.

```bash
python3 -m thesan_tmz.run_all /path/to/my_run
```

…and look at `/path/to/my_run/figures/`.

---

## Contents

- [Install](#install)
- [Check that it works](#check-that-it-works-2-minutes)
- [Analyse a run](#analyse-a-run)
- [What you get](#what-you-get)
- [Useful options](#useful-options)
- [What it reads](#what-it-reads)
- [Using it from Python](#using-it-from-python)
- [Troubleshooting](#troubleshooting)
- [How it works, briefly](#how-it-works-briefly)
- [License](#license)

---

## Install

There is nothing to compile. Clone the repository and install the Python packages:

```bash
git clone https://github.com/changhyun-cho-nyu/THESAN-analysis.git
```

```bash
cd THESAN-analysis
```

```bash
pip install -r requirements.txt
```

| package | needed for |
|---|---|
| `numpy`, `h5py`, `matplotlib` | everything (required) |
| `scipy` | smooth projection maps (each cell and star spread with the cubic-spline kernel over its own size); the 3D local-mesh page |
| `plotly` | the 3D local-mesh page (`18_bh_local_mesh.html`) |

Python 3.8 or newer. On a cluster, `module load python scipy-stack` usually provides
the first four.

Run the commands below from the repository folder (the one that contains
`thesan_tmz/`), or add that folder to your `PYTHONPATH`.

## Check that it works (2 minutes)

```bash
python3 -m thesan_tmz.selftest
```

This builds a small synthetic run in a temporary folder (snapshots, group catalogues,
every log file, six different feedback configurations), runs the whole pipeline on it
and checks the numbers against known answers. The last line should read
`N passed, 0 failed`. Add `--keep` to keep the synthetic run and its figures, to see
what the output looks like before you use a real run.

## Analyse a run

```bash
python3 -m thesan_tmz.run_all /path/to/my_run
```

`/path/to/my_run` can be the run folder (the one that contains `output/`) or the
`output/` folder itself. Figures go to `/path/to/my_run/figures/` (change it with
`--figdir`).

What happens:

1. It reads the configuration from the last snapshot and works out which feedback
   channels the run has.
2. It reads the log files (`blackholes.txt`, `blackhole_details/`, `sfr.txt`, …).
3. It measures the target galaxy in every snapshot (stellar mass, gas phases, black
   hole, …) and **caches** the result in `output/analysis_history.npz`. This is the slow
   part the first time; afterwards only new or changed snapshots are measured again.
4. It makes the figures and writes `report.txt`.

A run that is still going is fine: re-run the same command later and only the new
snapshots are processed.

**For a quick first look** at a large run, skip the slow parts:

```bash
python3 -m thesan_tmz.run_all /path/to/my_run --catalog-only --no-maps
```

This uses only the group catalogues (seconds instead of hours) and skips the
projection maps.

## What you get

| file | shows |
|---|---|
| `01_overview.png` | the galaxy over time: BH mass, stellar mass, gas phases, SFR, accretion rate, Eddington ratio, … |
| `02_bh_growth.png` | total BH mass and accretion rate, BH count and mergers, the most massive BHs |
| `03_star_formation.png` | star formation history and stellar growth |
| `04_energy.png` | energy budget of the box; AGN energy released and deposited, per channel, against the expected value |
| `05_scaling_*.png` | the galaxy against published relations (M★–M_halo, M_BH–M★, main sequence, MZR, M_BH–σ, …); the M★–M_halo population panel uses the FoF group mass, marks the target galaxy, shows the population's running median, and draws Moster+13 / Behroozi+13 dashed beyond the redshifts their fits cover (z ≤ 4 / ≤ 8); the MZR has (a) the galaxy's track vs z = 0 relations, (b) the clean centrals' gas 12+log(O/H) from the oxygen fraction vs Curti+24, Nakajima+23, Chemerynska+24, (c) dust-to-gas vs O/H M★–M_halo references: Moster+13, Behroozi+13, Behroozi+19 UniverseMachine (Table J1 obs./all/cen./excl.; solid for 10^10.5 ≤ M_peak ≤ 10^15 and z ≤ 10, dashed outside, cut at the fit's turnover) and Moster+18 EMERGE (Table 8 all centrals, nearest tabulated z, z = 8 the highest). the M_BH–M★ and M_BH–σ population points are the most massive single BH of each subhalo (`SubhaloBHMass`, the sum of all its BHs, only as a labelled fallback). M_BH–M★ references: Kormendy & Ho 13, Reines & Volonteri 15 (AGN, local E), Pacucci+23 JWST AGN z = 4–7 (±0.69 dex), UHZ1 (Bogdán+24), CEERS-1019 (Larson+23), GN-z11 (Maiolino+24) and M_BH/M★ = 0.1, 0.02, 0.001 |
| `06_injection_counters.png` | per-step injected energy of the collimated feedback (needs `--stdout`) |
| `07_axis_stability.png` | how much the jet axis wanders (runs with `BH_BIPOLAR_FEEDBACK`) |
| `08_accretion_internals.png` | accretion-model internals: raw vs capped rate, Eddington ratio (pre-cap demand and actual, up to 100× Eddington), BH environment |
| `09_conservation.png` | BH mass and AGN energy bookkeeping |
| `10_phase_diagram.png` | density–temperature diagram |
| `11_radial_profiles.png` | density, temperature, radial velocity, and the rotation curve (linear, 0–50 kpc, unresolved centre shaded) |
| `12_projections.png` | gas maps face-on and edge-on in the **jet frame** (the BH's axis), for the outflow check |
| `13_collimation.png` | outflow speed, temperature and mass vs angle from the jet axis: **the test of collimated feedback** |
| `14_stellar_ages.png` | star formation history from stellar ages |
| `15_catalog_evolution.png` | the galaxy as Subfind sees it, with the merger tree |
| `16_bh_population.png` | **every** BH in the last snapshot: mass vs host, Eddington ratio, offsets |
| `17_bh_tracks.png` | the history of every BH from `blackhole_details` |
| `18_bh_local_mesh.html` | interactive 3D view of each BH's cell in its local Voronoi mesh (open in a browser) |
| `19_slr_mesh.png` | runs with `SLR_BH`: how well the mesh is refined around the target galaxy's most massive BH — cell size and mass vs distance against the refinement target, the fraction of cells on target, and slices through the actual Voronoi cells |
| `20_galaxy_view.png` | the galaxy **face-on and edge-on** in its own spin frame; rows: all stars, stars < 10 Myr, intrinsic UV 1500 Å (L_ν at exactly 1500 Å from the spectrum tables; `--uv-recipe arepo` for AREPO's 1490–1510 Å average), gas; 3 stellar half-mass radii each side (a few hundred pc at z ~ 10; `--galaxy-extent` to set it). Black background, scale bar, a colour bar inside each row. A row that cannot be made is left out and the title says why |
| `21_gas_uv.png` | gas in grey with the stars' intrinsic UV (1500 Å) on top, face-on and edge-on, same frame as fig 20; the UV fades out over its faintest decades, thin contours one per dex. Not applicable without the run's spectrum tables |
| `22_kinematics.png` | (a) angle between the spins of the bound stars, all gas and star-forming gas, and of each to the galaxy's spin axis, in spheres of 0.5–5 stellar half-mass radii; (b) v/σ_z and v/σ_1D of all and young (< 10 Myr) bound stars in shells. Table in report.txt (KINEMATICS). Needs `SubhaloOffsetType` and a group-ordered snapshot (checked), else not applicable |
| `23_density_profile.png` | mean enclosed stellar density ρ(<r) and projected Σ(<R) (mean of x, y, z) of the bound stars, all and < 10 Myr, from ½ ε★ to 10 r½, unresolved r < 2.8 ε★ shaded; the galaxy's half-mass point; JWST compact systems (Baggen+23/24, GN-z11, Cosmic Gems clusters; sizes circularised, Chabrier masses) and the Hopkins+10 Σ_max. Numbers in report.txt (DENSITY). Same requirement as fig 22 |
| `24_stellar_mzr.png` | Z★ within R½ vs M★ of the clean centrals (median line) and the galaxy (gas for reference); Z★/Z_gas. Needs `SubhaloStarMetallicityHalfRad` |
| `25_iron.png` | (a) mass-weighted stellar ⟨[Fe/H]⟩ vs M★ of the clean centrals and the galaxy against Kirby+13 (z = 0 Local Group; dashed outside its mass range); (b) gas-phase [Fe/H] within R½; (c) [O/Fe] vs [Fe/H] of the galaxy's bound stars. Panels without their fields say so |
| `26_halo_components.png` | **gas, stars and dark matter** (rows), face-on and edge-on in the galaxy's spin frame (same axis as fig 20), over a halo-scale frame: 0.15 R200c of the target's host halo each side (≈35 kpc for a Milky-Way halo at z = 0; `--extent` when the catalogue has no R200c). Gas cells spread over their own size, stars and high-resolution DM (type 1) over their 16th-neighbour distance; four decades per row |
| `27_bh_merger_history.png` | the **merger history** of the target galaxy's BH (`--bh-id` to choose; else the most massive in `blackhole_details`): `blackhole_mergers` walked back from it gives every BH that merged into it, and into those. Every `blackhole_details` row drawn (long series thinned to their min/max envelope), the BH in blue, its progenitors in grey, against redshift: (a) mass, open circle = first logged row (seed), star = merger, dotted = swallowed BH to merger; (b) L_bol = ε_r Ṁ c² (the run's `BlackHoleRadiativeEfficiency`); (c) Ṁ/Ṁ_Edd. Rates as capped by the build, pre-cap demand faint. Reads 6- and 8-column merger logs (`RELATIVE_VELOCITY_CRITERION_FOR_MERGERS`) |
| `28_halo_gas_properties.png` | the **gas** in fig 26's frame (same spin axis, 0.15 R200c each side), face-on and edge-on: mass-weighted temperature, Σ_SFR (from `StarFormationRate`), mass-weighted Z_gas/Z_⊙ (the build's GFM solar value). Cells spread over their own size; T and Z over the 0.5–99.9 percentile range, SFR four decades. A row whose field is missing is left out and the title says why |
| `29_fof_population.png` | **every FoF group** at up to four redshifts (the nearest snapshot within |Δz| ≤ 0.5 of z = 14, 12, 10, 8, 6, 4, 2, 1, 0.5, 0, spread evenly, lowest always kept), after Aklant's BRAHMA/DREAMS panels: (a) M★,group vs M_group with Behroozi+19 and Moster+18 at each column's z, (b) largest individual BH_Mdot vs M_group, (c) most massive BH vs M★,group with Kormendy & Ho 13, Reines & Volonteri 15 (AGN), Pacucci+23 and the JWST BHs as in fig 05, (d) GroupGasMetallicity/Z_⊙ vs M★,group. Group quantities (`GroupMassType[:,4]` counts satellites' stars), physical M_⊙. Groups with low-res particles open grey; the target galaxy's group a large circle. BHs are given to groups through the group-ordered snapshot (`GroupOffsetType`/`GroupLenType`), checked against 2 R200c |
| `30_bh_journey.png` | **where the main BH's lineage sits**, 9 snapshots (3 × 3) from the first holding a progenitor to the last: stellar Σ (x–y, depth = width), 24 kpc wide, centred on galaxy A (core track). Red star = lineage BH (the most massive BH present among the final BH and its progenitors from `blackhole_mergers`, so its ID changes at a merger); C = the final BH's host at the last snapshot (stars within 2 kpc), found again by star IDs; B = central of A's FoF group when it is not A; diamonds = other BHs. Each header: lineage BH ID, mass, distance from A, C and the group centre; markers off the frame listed with distance. Skipped with `--no-maps` |
| `bh_table.txt` | one row per BH in the last snapshot |
| `core_track.hdf5` | the main galaxy followed through time from its dark-matter core (see below); never written into `output/` |
| `report.txt` | the run's configuration, checks, and **which figures apply**; also KINEMATICS (fig 22's numbers), DENSITY (fig 23's: r_e, Σ_eff, Σ(<100 pc), ρ(<10/20/50 pc)), METALLICITY (the galaxy's O/H, Z★, ⟨[Fe/H]⟩★ against Kirby+13, [O/Fe]; the clean centrals' offsets from Kirby+13), DUST-ATTENUATED M_UV (the galaxy's intrinsic and attenuated M_UV: Gnedin 2014 opacity × the THESAN dust-to-metal ratio DTM(z) of Vogelsberger+20) and CONTAMINATION: low-res (type 2 and 3) particles around the target's FoF group — members of the group and its main subhalo, the nearest one (clean-sphere radius in R200c), counts and the low-res mass fraction within 0.5–10 R200c, and where that fraction first exceeds 1e-4 … 0.1. Uses the map snapshot (`--map-snap`) |

**Not every run produces every figure, and that is expected.** The end of
`report.txt` (also printed on screen) labels each figure as *produced*, *not
applicable* to this build (with the reason), *skipped* on request, or **MISSING**.
Only MISSING means something went wrong.

**The main galaxy is followed through time, not taken as "group 0's central".**
A FoF group can hold two massive halos that have not merged yet, and SUBFIND
then gives the label "Subhalo 0" to one or the other from snapshot to snapshot,
so a history built from group 0's central jumps between galaxies. `run_all`
therefore first tracks the final central back in time from its dark-matter core
(the method of Rahul Kannan's `core_track.py`, same parameters: DM density peak,
own M200, tracers within ½ R200, the 200 innermost DM particles, ≥ 15 % share,
3 ckpc/h; "more massive before the merger" at mergers). The result is
`figures/core_track.hdf5` (a `tree.hdf5`-style file); the histories then take
that subhalo as the galaxy at each snapshot, its most massive BH as its BH, and
the tracked DM peak as the centre when it has no BH. The file is reused while
the run has no new snapshots; when it is out of date the old one is kept as
`core_track_end<NNN>_<code>.hdf5`. It needs group-ordered snapshots
(`SubhaloOffsetType`) and equal-mass DM; without them `run_all` says so and uses
group 0's central as before. `report.txt` has a MAIN-GALAXY TRACK block.

**BHs in low-resolution gas are hidden.** In a zoom, a BH can be seeded at the
edge of the high-res region inside a heavy low-res gas cell and then grow into a
huge, meaningless object far from the galaxy. A BH counts as low-res when less
than half of the gas mass within its `BH_Hsml` is high-res (the `HighResGasMass`
test that star formation uses). Such BHs are left out of figures 02(d), 08 and
16–19 and of `bh_table.txt`; `report.txt` lists them by ID. Box totals
(figs 02(a–c), 04, 09) still include them, because those must add up over the
whole box. Use `--show-lowres-bhs` to see them. Runs without `HighResGasMass` in
the snapshots keep every BH.

## Useful options

| option | meaning |
|---|---|
| `--figdir DIR` | where to write the figures |
| `--snapshots 0-40` or `0,10,20` | only these snapshots |
| `--catalog-only` | use the group catalogues only (fast; no apertures, gas phases or kinematics) |
| `--map-snap N` | make the maps, kinematics, density profile, metallicity and the contamination block (figs 10–14, 20–25) from snapshot N instead of the last one. File names stay the same, so add `--figdir` to keep both sets. A snapshot without particle data skips them with a message |
| `--no-maps` | skip the projection figures (10–14, 20, 21), which are slow |
| `--stdout run.out` | the run's stdout file(s), comma-separated for restarts; enables fig 06 and the energy ledger |
| `--bh-id ID` | follow this BH instead of the default one |
| `--centre bh,subhalo,group,potmin,densest` | centring methods to try, in order |
| `--radii 1,2,5,10,30` | aperture radii in physical kpc |
| `--extent 20` | half-size of the maps, kpc (figs 12, 13) |
| `--galaxy-extent` | half-size of figs 20 and 21, kpc; default 3 stellar half-mass radii, clamped to 0.1-20 kpc |
| `--uv-recipe point\|arepo` | stellar UV in figs 20, 21: `point` (default) = L_ν at exactly 1500 Å; `arepo` = the 1490–1510 Å average AREPO's `MRT_FOF_1500` uses for `Subhalo_Luminosity1500`. The UV-check line against the catalogue always uses `arepo` |
| `--spectra-dir DIR` | folder with the spectrum tables (UV in figs 20, 21). The file names come from the run's `SpectrumTablePath` / `PopIIISpectrumTablePath`; a run that names none uses `bpass_spectra_bin_chab100_v2.2.1.hdf5` and `pop3_spectra.log-flat.M2p0-250p0.hdf5`. A missing file is skipped (those stars get no UV; the figure title says so). Default: `/scratch/chcho/Arepo_GFM_Tables` when that folder exists (so on Trillium you need not give it) |
| `--mesh-bhs 10` | 3D page for this many most massive BHs (`0` skips it) |
| `--show-lowres-bhs` | keep BHs that sit in low-res gas in the per-BH figures (hidden by default) |
| `--total-mass` | use the total bound mass of each subhalo instead of the mass within twice the half-mass radius |
| `--rebuild` | ignore the cache and measure every snapshot again |
| `--title "Run A"` | text added to every figure title |

`python3 -m thesan_tmz.run_all --help` lists them all.

## What it reads

Everything in the run's `output/` folder that exists; nothing is required except
snapshots or catalogues.

| file(s) | used for |
|---|---|
| `snapdir_NNN/snap_NNN.*.hdf5` or `snap_NNN.hdf5` | galaxy measurements, maps, every BH |
| `groups_NNN/fof_subhalo_tab_NNN.*.hdf5` | galaxy masses, sizes, centres (Subfind) |
| `tree.hdf5` | the main branch of the merger tree |
| `blackholes.txt`, `blackhole_details/`, `blackhole_mergers/` | BH growth, accretion, mergers |
| `sfr.txt`, `energy.txt` | star formation and energy budget |
| the run's stdout (`--stdout`) | feedback counters and the local-injection energy ledger |

Units, cosmology and the feedback configuration are read from the snapshot headers,
so there is nothing to set by hand.

## Using it from Python

Every figure is also a function, and the measurements are plain arrays:

```python
from thesan_tmz import arepo_io, history, evolution, bh_population
from thesan_tmz.plotstyle import apply_style

apply_style()
out = "/path/to/my_run/output"

hist = history.load_history(out)          # cached measurements, one row per snapshot
print(hist["z"], hist["mstar_r30"], hist["bh_mass_msun"])

snap = arepo_io.Snapshot(out, 42)          # one snapshot
gas = snap.part(0, ["Coordinates", "Masses", "Density"])
table = bh_population.bh_table(snap)       # every BH in it
```

`thesan_tmz/__init__.py` lists the modules and what each one does.

## Troubleshooting

| symptom | what to do |
|---|---|
| `No module named 'numpy'` (or `h5py`, …) | activate the environment you installed into, or `module load python scipy-stack` |
| `No module named 'thesan_tmz'` | run from the repository folder, or add it to `PYTHONPATH` |
| a figure is listed as **MISSING** in `report.txt` | the reason column says which file it needed; check that file exists in `output/` |
| fig 06 is missing | pass the run's stdout with `--stdout` |
| fig 18 is not applicable | `pip install scipy plotly` |
| the first run takes hours | normal for many large snapshots; use `--catalog-only` for a quick look, or `--snapshots` for a subset. Later runs reuse the cache |
| numbers look stale after you changed the code | the cache notices code changes itself; `--rebuild` forces a full rebuild |
| a run on a cluster login node is killed | run it as a batch job |

Set `THESAN_TMZ_TRACEBACK=1` to see full Python tracebacks instead of one-line
failure messages.

## How it works, briefly

- **Two kinds of numbers, never mixed.** Galaxy-wide quantities (stellar mass, SFR,
  size, halo mass) come from the Subfind catalogue. Spatially resolved quantities
  (apertures, gas phases, profiles, maps) come from the snapshot particles.
- **The target galaxy** is the central galaxy of the most massive halo (FoF group 0),
  which in a zoom is the halo the run is about. Its black hole is the one the figures
  follow (or the one you choose with `--bh-id`); `16_bh_population.png` and
  `bh_table.txt` cover all the others.
- **Code units are converted once**, in `units.py`, including all the powers of the
  scale factor *a* and *h*. The Eddington rate uses the run's own radiative efficiency
  and is checked against the simulation's own `BH_MdotEddington`.
- **Every figure is independent**: if one fails, the others are still made and the
  failure is reported.

---

## License

MIT: free to use, change and share, including in your own projects, as long as the
copyright notice is kept. See [`LICENSE`](LICENSE).

*Questions or problems: open an issue on this repository.*
