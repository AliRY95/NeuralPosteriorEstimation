* First assumption was that parameter space is $\Theta = \[\kappa, d_{\tau} \]$ with fixed preferred direction.

 * Next, added the location dependancy of preferred direction, where at each location:
   
 $\vec{\theta_0(x)} = \dfrac{\vec{\nabla C(x)}}{|\vec{\nabla C(x)}|}$
 
* Chemical gradient equation, assuming source points, diffusing radially symmetric at distance r from each source:

$D \nabla^2 C(r) - \lambda C(r) = - Q \delta (r)$

with asympthotic solution


$C(r) = \dfrac{Q}{2 \pi D} K_0 (\dfrac{r}{L}), \quad L = \sqrt{D/\lambda},\quad K_0 = \text{Modified Bessel function of second kind.}$
* The over all chemical gradient at each point is the net effect of closest point sources.
* New parameter space: $\Theta = \[\kappa, d_{\tau}, Q, D, \lambda, (x_i,y_i)\]$ where $i = 1, \dots, B$ are the closest B point sources.
* First, assuming 1 single source point fixed in domain.
* For cases with cancer cells, we don't have any physical insights into some parameters such as Q, D, lambda. So, it makes more sense to use a wider prior for these values and with some help from SNPE, gradually converge to the actual values for these parameters.
* For the chemical field, let's just assume Q = Q / D, lambda = lambda / D.

## Project directories

Paths in the commands below are relative to the `code` directory:

- `NN/`: saved networks and their metadata.
- `plot/`: generated plots; experimental trajectory plots go in `plot/experimental/`.
- `data/`: auxiliary outputs such as synthetic evaluation CSVs.
- `experimental_data/`: raw ND2 files and experimental-derived CSVs. This
  directory is ignored by Git, as are generated plots and model weight files.
  Create it with `mkdir -p experimental_data` in a fresh checkout; ignored
  experimental files are not included in the repository.

## Simulating multiple targets

The cancer-field simulator supports stationary targets with linearly summed
concentrations and gradients. Walkers do not stop on contact; the existing
gradient-dependent slowdown is applied to the magnitude of the **summed**
gradient. Its reference threshold is based on the strongest individual
source, so it remains identical to the single-target rule when there is one
target. The gradient and speed are updated at turn events, not continuously
along each segment; a walker can pass through a target between updates.
At a target center the gradient is singular and the walker freezes. This is
a modeling convention, not a validated crowding model.

```python
from simulator_trajectory import simulate_population, mean_first_passage_time

theta = {"kappa": 2.0, "d_tau": 0.2, "target_L": 0.25}
config = {
    "field_type": "cancer",
    "target_L_mode": "direct",
    "targets": [
        {"x": 0.0, "y": 0.0, "Q": 0.01},
        {"x": 10.0, "y": 5.0, "Q": 0.02},
    ],
    "initial_x": -5.0,
    "T_max": 50.0,
    "seed": 123,
}
walkers = simulate_population(theta, {**config, "N_pop": 10})
summary = mean_first_passage_time(theta, config, capture_radius=0.8, n_repeats=100)
```

Each target can omit `Q` if `target_Q` is provided in the configuration.
Existing `target_x0`, `target_y0`, and `target_Q` single-target configurations
remain supported. When `targets` is present, it takes precedence over those
legacy coordinates. The `first_target_passage_time` helper reports the first
contact time and the zero-based target index. It interpolates between turn
points; MFPT analysis excludes crossings beyond `T_max` and requires an
explicit capture radius for multiple targets. This differs from the old MFPT
calculation, which only checked recorded turn points. Simulations return the
last turn point even if it is beyond `T_max` for interpolation purposes.

The cancer kernel is `Q / (2*pi) * K0(sqrt(p) * r)`. In `physical_length`
mode, `p = 1 / target_L**2`, so `target_L` is the spatial decay length.
For compatibility with existing checkpoints, `direct` mode uses
`p = target_L`, while `legacy` mode (the default) uses
`p = 10**(-target_L)`. Thus `target_L` in the old direct mode is **not** a
physical length. The legacy concentration
function also assigns a finite placeholder inside a small neighborhood of
each source; its near-center plot is not a physically resolved cell profile.
Set `turn_bias_mode="wrapped"` to use the shortest angular difference for
rotation-consistent turning. The default `legacy` turning behavior is retained
for compatibility with old checkpoints.

## Experimental ND2 trajectories

The experimental files in `experimental_data/` are 101-frame, four-channel ND2 stacks.
The scripts are in `exp_postprocessing/`. Run the following commands as
modules from this `code` directory so they can import the shared simulator and
checkpoint utilities; relative input and output paths are also resolved here.
For example, run the first-pass cleaner with:

```bash
pip install "nd2>=0.12" "numpy>=1.26" "scipy>=1.11"
python -m exp_postprocessing.experimental_trajectories experimental_data \
    -o experimental_data/cleaned
```

It writes one CSV per ND2 file. Each row contains the source file, cell ID,
heuristic cell type, channel metadata, frame/time, coordinates in pixels and
micrometres, object measurements, and track mobility.

The files do not encode NK/target labels. Until the staining protocol is
known, the cleaner labels the most mobile fraction as `NK` and the remainder
as `target`; this can be changed with `--nk-fraction`. Treat these labels as
provisional.

## Selecting one-NK/one-target pairs

To select pairs suitable for the current model:

```bash
python -m exp_postprocessing.select_single_target_pairs \
    experimental_data/cleaned/Donor_1_01_No_Treatment_1.csv \
    -o experimental_data/pairs
```

By default, an NK must share at least 20 frames with a target, remain within
20 micrometres of that target for at least 80% of shared frames, have no second
target within that radius for at least 80% of shared frames, and keep the same
nearest target for at least 80% of shared frames. Selected NK and target IDs
are one-to-one globally. The command writes a `pairs.csv` manifest and one
trajectory CSV per pair. Adjust `--radius-um` and the fraction thresholds if
the initial selection is too strict or too permissive.

## Preparing NK-only observations

The current simulator uses a stationary target at `(1.0001, 1.0001)`. To
translate the selected pair trajectories into that coordinate system and keep
only the NK trajectory:

```bash
python -m exp_postprocessing.prepare_nk_observations \
    experimental_data/pairs/Donor_1_01_No_Treatment_1 \
    -o experimental_data/nk_observations_fixed_target.csv \
    --initial-angle-deg -135
```

The output contains translated NK coordinates, target-relative coordinates,
distance to target, bearing from/to target, and the NK motion heading. The
first heading in each trajectory is undefined because it has no preceding
frame. Each trajectory is additionally rotated independently so that its
initial target-to-NK bearing is `-135` degrees with the command above. If
`--initial-angle-deg` is omitted, the script defaults to `-45` degrees.

To plot the translated trajectories:

```bash
python -m exp_postprocessing.plot_nk_observations \
    experimental_data/nk_observations_fixed_target.csv \
    -o plot/experimental
```

This writes an all-pairs overlay and a panel plot with one subplot per pair.

## Experimental-style model

The experimental-model pipeline uses target-centered coordinates, rotates each
trajectory so its initial NK position is on the negative x-axis, and resamples
all observations to 50 frames. It trains a flattened MAF over `kappa`,
`d_tau`, direct cancer-field coefficient `target_L`, and speed `s`:

```bash
python -m exp_postprocessing.prepare_experimental_model_data \
    experimental_data/nk_observations_fixed_target.csv \
    -o experimental_data/experimental_model_data.csv \
    --window 50
python train_experimental_model.py \
    --observations experimental_data/experimental_model_data.csv \
    --n-sim 2000 \
    --save NN/experimental
```

The trainer now samples uniformly from `t=0` to `T_max`, matching the
inference loader. Older experimental checkpoints were trained with samples
from `t=1` to `T_max`; the inference script warns about this mismatch.
Inference can use the resulting checkpoint with
`python -m exp_postprocessing.infer_nk_trajectory --all-pairs`.

## Inferring parameters from NK trajectories

The experimental-style checkpoint can be used for every selected pair:

```bash
python -m exp_postprocessing.infer_nk_trajectory \
    --checkpoint NN/experimental_final/posterior_flat_experimental_cancer.pt \
    --input experimental_data/experimental_model_data.csv \
    --all-pairs
```

The experimental checkpoint contains a four-parameter posterior for `kappa`,
`d_tau`, direct field coefficient `target_L`, and speed `s`, trained on 50-step
target-centered trajectories.

The experimental MFPT comparison is available as
`python -m exp_postprocessing.compare_experimental_mfpt --help`.

## Multi-target model

`train_multitarget_model.py` trains a separate flattened MAF over the same
four parameters: `kappa`, `d_tau`, physical length `target_L`, and
speed `s`. Each simulation has one NK cell initially at the origin and a
balanced count of 1–5 stationary targets. Their positions are sampled
independently and uniformly by area inside a circle centered on the initial NK
cell, all with the same fixed source strength. The initial heading is uniform
on the circle. No cell-exclusion or target-target spacing model is imposed.

The default 80 µm placement radius is a provisional data-based choice: across
811 first observations of heuristic NK tracks in the three cleaned recordings,
the pooled median distance to the fifth nearest heuristic target was about
80.1 µm. Cell types are mobility-based guesses, and a uniform disk is not a
fitted distribution of experimental neighborhoods.

From `code/`, for example:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python train_multitarget_model.py \
    --n-sim 200000 --n-validation 2000 --workers 4 \
    --radius-um 80 --device cuda --feature-mode summary \
    --sequence-length 50 --save NN/multitarget_summary
```

Pass `--sequence-length 400` to simulate longer trajectories (`T_max = 399`)
as in the pre-refactor scripts; summary-mode checkpoints remain 57-dimensional
and automatically record `sequence_length` and `--density-estimator` (`nsf` by
default, or `maf`) for inference and validation. Use `--device cpu` if CUDA is
unavailable, `--feature-mode raw` for the raw
165-feature representation, or change `--workers`, `--max-epochs`, and
`--patience` to fit available resources. Simulation is CPU-parallel; training
uses the chosen device. The metadata records the configuration,
parameterization, count distribution, and held-out synthetic log probabilities
by target count. These scores do not establish calibration or experimental
accuracy. To estimate 90% marginal interval coverage and RMSE on fresh synthetic
scenes and write a separate report next to the checkpoint:

```bash
python -m test.validate_multitarget
```

For a one-target-only RMSE and interval-coverage check, run:

```bash
python -m test.validate_multitarget --target-count 1 --scenes 500 \
    --output NN/multitarget_summary/single_target_validation.json
```

To compare the one-target and multi-target checkpoints on shared single-target
simulations, including the legacy model's training-time and inference-time
input conventions, run:

```bash
python -m test.compare_single_target_models
```

The report is saved to `data/single_target_comparison.json`. It uses
experimental-derived initial-distance samples but simulated parameters and
trajectories; it is not an experimental accuracy estimate.

With `--feature-mode summary` (the default), the input is 57 rotation-,
translation-, and target-order-invariant summary statistics covering step
speeds, turning angles, path tortuosity, target proximity, and chemotactic
turn/alignment statistics evaluated at four reference decay lengths. With
`--feature-mode raw`, the input is 50 NK positions and normalized times,
followed by five distance-sorted target `(x, y, presence)` slots. Time is
resampled to 50 points over each observation.
The simulation runs from 0 to 49 time units, so `s` is distance per simulation
time unit, not automatically a speed per second. Variable experimental
durations require further calibration. The checkpoint expects known target
positions; the existing single-pair CSV alone does not provide a multi-target
scene. To use it, provide two CSVs in the same coordinate system:

```text
# nk.csv: one NK trajectory
frame,x,y
0,0,0
1,1,0

# targets.csv: one stationary target per row
x,y
10,5
20,-5
```

Then run:

```bash
python -m exp_postprocessing.infer_multitarget_trajectory \
    --trajectory nk.csv --targets targets.csv --samples 1000
```

The trajectory may use `time_s` instead of `frame`. Supply 1–5 targets within
the checkpoint's training radius of the initial NK position. Multi-target and
legacy single-target checkpoints require their respective inference scripts.
The prior multi-target checkpoints in `NN/multitarget/` and
`NN/multitarget_physical/` use raw coordinates (and `direct` coefficients /
`legacy` turning for `NN/multitarget/`); they are not interchangeable with
the summary-statistic model in `NN/multitarget_summary/`. The simulator normalizes the gradient when choosing
the preferred direction, and its gradient-dependent speed effect can be very
small. A decay length may therefore remain hard to identify even with the
correct units. More training alone does not establish identifiability or
experimental validity.

## Tests and evaluation

Run the test suite from the `code` directory with `python -m pytest test`.
The synthetic posterior evaluation utility is in `test/posterior_test.py`;
the MFPT evaluation command can be run with `python -m test.test_mfpt --help`.
The older synthetic evaluation reused one random seed for every trajectory
in training and evaluation, producing highly optimistic results. Training and
evaluation now use distinct reproducible random streams; old checkpoints are
not retrained by this change.
