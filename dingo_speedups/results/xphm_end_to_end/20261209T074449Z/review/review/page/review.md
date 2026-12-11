# XLALSimInspiralFDMultiPhase against one XLALSimInspiralFD call per phase

LAL 8.0.1.1, LALSimulation 7.0.1.1, on node2397; seed 2, tolerance 1e-10 on max |dh| / max |h| over frequency. Every draw is IMRPhenomXPHM, its spins converted as DINGO converts them, and is evaluated both ways: one XLALSimInspiralFDMultiPhase call at all its phases, and one XLALSimInspiralFD call per phase.

* DINGO-like: The ranges of a DINGO model's prior (chirp mass 10 to 180, mass ratio 1/8 to 1, spins to 0.99, isotropic), 20 to 448 Hz at 0.125 Hz, f_ref 20 Hz, nine phases on a DFT grid, default settings.
* wide: Total mass 5 to 1000, mass ratio to 1/50, f_min 10 to 40 Hz, f_max 448 to 2048 Hz, delta_f 1/16 to 1 Hz, f_ref 0 or others, 1 to 11 phases, other mode arrays, and settings the function hands to one call per phase (other precession versions and conventions, multibanding off), with edge cases: aligned, zero and extreme spins, equal masses, face-on.

## Outcomes

| | draws | one call, within the tolerance | one call per phase (identical) | both refuse | unstable for both | spins not convertible | failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINGO-like | 20000 | 18950 | 1050 | 0 | 0 | 0 | 0 |
| wide | 20000 | 15009 | 4976 | 10 | 5 | 0 | 0 |

Failures would be: only one route refusing, only one flagged unstable, a different first frequency series, or a difference above the tolerance. 0 chunks of draws did not run.

## Agreement

Over the draws the one call evaluates (within the tolerance):

| | draws | relative difference: median | 99.9th percentile | largest | mismatch: median | largest |
|---|---:|---:|---:|---:|---:|---:|
| DINGO-like | 18950 | 1.25e-15 | 7.04e-15 | 2.38e-14 | 5.29e-31 | 6.22e-28 |
| wide | 15009 | 1.75e-15 | 9.71e-14 | 2.90e-13 | 1.26e-30 | 8.25e-26 |

The mismatch uses aLIGO's design sensitivity from f_min to f_max, is the worst over phases and polarisations, and is not maximised over time or phase; it is computed from the difference of the two waveforms, so it keeps its precision at round-off.

![Relative differences](differences.png)

![Mismatches](mismatches.png)

![Across the parameter space](parameters.png)

## Speed

| | time of the single calls / time of the one call: 10th percentile | median | 90th percentile |
|---|---:|---:|---:|
| DINGO-like | 5.16 | 5.74 | 6.31 |
| wide | 1.21 | 4.91 | 7.77 |

![Speed-up](speedups.png)

## By setting

Each setting's draws by outcome: The function shares the work between the phases for some (within the tolerance), and hands the others to one call per phase, whose draws agree exactly.

| setting | draws | one call, within the tolerance | one call per phase (identical) | both refuse | unstable for both | spins not convertible | failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| default | 31926 | 29135 | 2791 | 0 | 0 | 0 | 0 |
| PrecVersion 102 | 303 | 0 | 303 | 0 | 0 | 0 | 0 |
| PrecVersion 104 | 274 | 0 | 274 | 0 | 0 | 0 | 0 |
| PrecVersion 220 | 271 | 230 | 36 | 0 | 5 | 0 | 0 |
| PrecVersion 223 | 299 | 266 | 33 | 0 | 0 | 0 | 0 |
| PrecVersion 224 | 307 | 265 | 42 | 0 | 0 | 0 | 0 |
| PrecVersion 300 | 294 | 253 | 41 | 0 | 0 | 0 | 0 |
| PrecVersion 320 | 274 | 0 | 264 | 10 | 0 | 0 | 0 |
| angle multibanding threshold 0 | 1004 | 0 | 1004 | 0 | 0 | 0 | 0 |
| convention 0 | 169 | 120 | 49 | 0 | 0 | 0 | 0 |
| convention 1 | 187 | 161 | 26 | 0 | 0 | 0 | 0 |
| convention 5 | 205 | 10 | 195 | 0 | 0 | 0 | 0 |
| convention 6 | 190 | 12 | 178 | 0 | 0 | 0 | 0 |
| convention 7 | 208 | 15 | 193 | 0 | 0 | 0 | 0 |
| mode array (2,1) | 43 | 37 | 6 | 0 | 0 | 0 | 0 |
| mode array (2,1) (3,2) | 78 | 62 | 16 | 0 | 0 | 0 | 0 |
| mode array (2,1) (3,2) (4,4) | 112 | 97 | 15 | 0 | 0 | 0 | 0 |
| mode array (2,1) (3,3) | 90 | 68 | 22 | 0 | 0 | 0 | 0 |
| mode array (2,1) (3,3) (3,2) | 114 | 100 | 14 | 0 | 0 | 0 | 0 |
| mode array (2,1) (3,3) (3,2) (4,4) | 141 | 112 | 29 | 0 | 0 | 0 | 0 |
| mode array (2,1) (3,3) (4,4) | 121 | 108 | 13 | 0 | 0 | 0 | 0 |
| mode array (2,1) (4,4) | 73 | 58 | 15 | 0 | 0 | 0 | 0 |
| mode array (2,2) | 70 | 55 | 15 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) | 69 | 61 | 8 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (3,2) | 104 | 94 | 10 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (3,2) (4,4) | 155 | 125 | 30 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (3,3) | 112 | 94 | 18 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (3,3) (3,2) | 147 | 127 | 20 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (3,3) (3,2) (4,4) | 223 | 197 | 26 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (3,3) (4,4) | 147 | 126 | 21 | 0 | 0 | 0 | 0 |
| mode array (2,2) (2,1) (4,4) | 119 | 102 | 17 | 0 | 0 | 0 | 0 |
| mode array (2,2) (3,2) | 64 | 58 | 6 | 0 | 0 | 0 | 0 |
| mode array (2,2) (3,2) (4,4) | 107 | 90 | 17 | 0 | 0 | 0 | 0 |
| mode array (2,2) (3,3) | 69 | 64 | 5 | 0 | 0 | 0 | 0 |
| mode array (2,2) (3,3) (3,2) | 108 | 97 | 11 | 0 | 0 | 0 | 0 |
| mode array (2,2) (3,3) (3,2) (4,4) | 159 | 134 | 25 | 0 | 0 | 0 | 0 |
| mode array (2,2) (3,3) (4,4) | 106 | 87 | 19 | 0 | 0 | 0 | 0 |
| mode array (2,2) (4,4) | 63 | 48 | 15 | 0 | 0 | 0 | 0 |
| mode array (3,2) | 32 | 29 | 3 | 0 | 0 | 0 | 0 |
| mode array (3,2) (4,4) | 70 | 56 | 14 | 0 | 0 | 0 | 0 |
| mode array (3,3) | 40 | 31 | 9 | 0 | 0 | 0 | 0 |
| mode array (3,3) (3,2) | 89 | 80 | 9 | 0 | 0 | 0 | 0 |
| mode array (3,3) (3,2) (4,4) | 120 | 102 | 18 | 0 | 0 | 0 | 0 |
| mode array (3,3) (4,4) | 63 | 56 | 7 | 0 | 0 | 0 | 0 |
| mode array (4,4) | 37 | 31 | 6 | 0 | 0 | 0 | 0 |
| mode multibanding threshold 0 | 1044 | 906 | 138 | 0 | 0 | 0 | 0 |

## Reproduce

In an environment with this LALSuite build (numpy and matplotlib besides):

```
python review_multiphase.py run --lal-site LALSITE --dingo-draws 20000 --wide-draws 20000 --num-processes 16 --seed 2 --output-dir OUT
```
