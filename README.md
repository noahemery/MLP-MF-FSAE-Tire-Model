# FSAE Tire Model

Predicts the forces a race tire makes, so Formula Kentucky's lap simulation can use them. It fits Pacejka's Magic Formula, the standard set of tire force equations, to test rig data for six tires.

![Two charts. Side force rises with slip angle and levels off, shown at three loads. Below, the error on an unseen tire: the neural network does worse than a model that ignores tire size in three of four force types.](docs/overview.png)

*Drawn by [`docs/plot_readme.py`](docs/plot_readme.py). Tire data: Calspan Corporation and the FSAE Tire Test Consortium (TTC), Round 9.*

## What We Found

- **Tire size alone doesn't predict a new tire here.** I trained a neural network to predict the formula's parameters from tire size, then tested it on a tire it never saw. A model that ignores size did better in three of four force types. Six tires in three sizes aren't enough to learn the trend.
- **So the team's module uses a separate fit for each tire.** `tire_predict.py` raises an error for a tire that wasn't tested, unless you ask for the rough fallback.
- **Pressure is the best lead.** Each force fit mixes runs at 6 to 9 inflation pressures. Adding pressure to the overturning moment fit cut its error on held-out data from 10.1% to 8.2%.

## Use It

`tire_predict.py` needs only NumPy.

```python
import tire_predict as tp

tp.lateral_force(F_z=800, slip_angle_deg=5, camber_deg=0,
                 tire="16.0X7.5-10 R20 7.0")   # about 1765 N
```

[USAGE.md](USAGE.md) covers every function, units, and signs.

## How Accurate It Is

Only errors on held-out data count as results here. For overturning moment, the error averages 8.2% with pressure (5.5 to 10.8% across the six tires) and 10.1% without, as a share of the 95th percentile moment.

The four force fits haven't been scored on held-out data yet. How closely they follow the data they were fitted to is in [USAGE.md](USAGE.md#accuracy). The weakest is combined side force.

## Who Built What

William Young wrote `magic.py`, the core physics. Noah Emery built what sits on top of it: the fitting pipeline, the neural network experiments, the overturning moment fit, and `tire_predict.py`.

## Where Things Are

| File | Purpose |
|---|---|
| `tire_predict.py` | The module the team uses |
| `magic.py` | The physics and the original fits |
| `fit_pipeline.py` | Runs every fit from one configuration |
| `train.py`, `sweep.py`, `mf_torch.py` | The neural network experiments |
| `audit_literals.py`, `verify_mx.py` | Check that the pipeline still matches `magic.py` |
| `analysis/` | Studies of pressure, overturning moment, and aligning torque |
| `DECISIONS.md` | Why things are the way they are |
| `tire_model.py` | Old, with outdated parameters. Don't use it. |

# Reference

## Model Structure

Three fitted layers, each a two-pass nonlinear least squares.

**Pass one** fits B, C, D, E, S_h, S_v independently per constant-load segment.
**Pass two** fits the low-level P or R parameters against all segments at once,
enforcing the load and camber dependence of those intermediates.

| Layer | Intermediates | Low-level params | Count |
|---|---|---|---|
| Lateral pure slip | B, C, D, E, S_hy, S_vy | PDY1-3, PCY1, PKY1-7, PHY1-2, PEY1-5, PVY1-4 | 22 |
| Longitudinal pure slip | B, C, D, E, S_hx, S_vx | PDX1-2, PCX1, PKX1-3, PHX1-2, PEX1-4, PVX1-2 | 14 |
| Combined G_x | B_gx, C_gx, E_gx, S_hgx | RBX1-3, RCX1, REX1-2, RHX1 | 7 |
| Combined G_y | B_gy, C_gy, E_gy, S_hgy, S_vgy | RBY1-4, RCY1, REY1-2, RHY1-2, RVY1-6 | 15 |

Overturning moment is fitted for all six tires. Aligning torque has a first pass
only and isn't in `tire_predict.py` yet. See `DECISIONS.md`.

## Tire Specs And Their Runs

Spec names encode size, compound code, and rim width in inches.

### Lateral (from `cornering_SI`)

| Spec | Tire | Rim | Runs |
|---|---|---|---|
| `160X75_R20_70` | Hoosier 16.0X7.5-10, R20, C2000 | 7.0" | 4, 5, 6 |
| `160X75_R20_80` | Hoosier 16.0X7.5-10, R20, C2000 | 8.0" | 7, 8, 9 |
| `205X70_R20_70` | Hoosier 20.5X7.0-13, R20 | 7.0" | 16, 17, 18 |
| `205X70_R20_80` | Hoosier 20.5X7.0-13, R20 | 8.0" | 19, 20, 21 |
| `180X60_R20_60` | Hoosier 18.0X6.0-10, R20 | 6.0" | 27, 28, 29 |
| `180X60_R20_70` | Hoosier 18.0X6.0-10, R20 | 7.0" | 30, 31, 32 |

### Longitudinal And Combined (from `straight_SI`)

| Spec | Tire | Rim | Runs |
|---|---|---|---|
| `205X70_R20_70` | Hoosier 20.5X7.0-13, R20 | 7.0" | 50, 51, 52 |
| `205X70_R20_80` | Hoosier 20.5X7.0-13, R20 | 8.0" | 53, 54, 55 |
| `180X60_R20_60` | Hoosier 18.0X6.0-10, R20 | 6.0" | 68, 69, 70 |
| `180X60_R20_70` | Hoosier 18.0X6.0-10, R20 | 7.0" | 71, 72, 73 |

There are no `straight_SI` runs for 16.0X7.5-10, so longitudinal and combined
slip cover two tire sizes while lateral covers three.

Pure-slip longitudinal fits use segments where `mean(|SA|)` is near zero.
Combined-slip fits reuse the same raw files but select the segments where slip
angle is meaningfully nonzero.

Note that the file set used to compute `F_z0` for a spec is not always the same
as the file set that gets segmented into fitted cases. This is intentional.

## Data Conventions

From the `.mat` channels:

| Channel | Meaning | Conversion |
|---|---|---|
| `FZ` | Vertical load | Sign inverted in use: `F_z = -FZ` |
| `FY` | Lateral force | Sign inverted in use: `F_y = -FY` |
| `FX` | Longitudinal force | Used as-is |
| `SA` | Slip angle, degrees | `alpha = tan(SA * pi / 180)` |
| `SL` | Slip ratio | Dimensionless, used as-is |
| `IA` | Inclination (camber), degrees | `gamma = sin(IA * pi / 180)` |
| `ET` | Elapsed time, seconds | Used for sweep-duration filtering |

`F_z0` is the mean absolute load across a spec's designated raw files.

Getting these conversions wrong is silent, not loud. Nothing raises, the curve
just comes out wrong. Check them first when a fit looks strange.

Tire geometry is not in the `.mat` files. It comes from line one of the paired
`.dat` file, which carries `Tire_Name` in the form
`<OuterDiameter>X<Width>-<RimDiameter>` plus a separate `Rim_Width` field, both
in inches.

`R20` is a compound code and is constant across every run in this dataset, so
it carries no information. `C2000` appears only on the 16.0X7.5-10 runs, which
means compound is confounded with size on that one tire.

## Running A Fit

```bash
pip install -r requirements.txt
python run_baseline.py
```

This runs all the fits in parallel. The 18 force fits took 31 minutes with 10
workers. [RUNBOOK.md](RUNBOOK.md) covers the neural network runs.

## Known Issues

- `tire_model.py`'s hardcoded parameter lists are the older 20-parameter
  lateral form and do not match what `magic.py` currently fits. Do not use them
  as a reference.
- Fitting bounds and segmentation thresholds were tuned by trial and error
  against the data actually received, not derived from spec sheets.
- Several parameters are weakly identified. See `DECISIONS.md`.
