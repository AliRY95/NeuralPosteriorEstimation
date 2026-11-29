# 04 How to run things

> Agent note: written by an AI agent on 2026-11-29. Defaults were read from each script's `argparse` block.
> The commands were **not** executed as a pipeline during the scan. Last checked: 2026-11-29.

## Environment

    source ../myEnv/bin/activate        # Python 3.12.3, sbi 0.25.0, torch 2.5.1
    # or call ../myEnv/bin/python directly

Run everything from the repository root. The scripts load `NN/`, `experimental_data/` and `data/` with
relative paths, so the working directory matters.

## A. Multi-target posterior (the main model)

Train (readme command, which sets the same values as the defaults, except `--device`):

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python train_multitarget_model.py \
        --n-sim 200000 --n-validation 2000 --workers 4 --radius-um 80 \
        --device cuda --feature-mode summary --sequence-length 50 --save NN/multitarget_summary

The checkpoint in `NN/multitarget_summary` was made with a different script version: MAF, 30 epochs.
To reproduce it, add `--density-estimator maf --max-epochs 30`. See `08`.

Validate (synthetic scenes; writes a report next to the checkpoint):

    python -m test.validate_multitarget
    python -m test.validate_multitarget --target-count 1 --scenes 500 \
        --output NN/multitarget_summary/single_target_validation.json

Compare with the legacy single-target model on the same scenes (both checkpoints are hard-coded):

    python -m test.compare_single_target_models      # writes data/single_target_comparison.json

Infer one NK trajectory with known targets (two CSVs in one frame: `nk.csv` with `x,y` and `frame` or
`time_s`; `targets.csv` with `x,y`):

    python -m exp_postprocessing.infer_multitarget_trajectory \
        --trajectory nk.csv --targets targets.csv --samples 1000

Output defaults to `experimental_data/multitarget_inference_summary.csv`.

## B. Experimental pipeline (ND2 → inference)

1. Clean the ND2 files (needs `nd2`, `numpy`, `scipy`):

       python -m exp_postprocessing.experimental_trajectories experimental_data -o experimental_data/cleaned

   Each file gives one CSV with detections and tracks. The NK labels are provisional (mobility-based).
2. Select one-NK/one-target pairs from one cleaned recording:

       python -m exp_postprocessing.select_single_target_pairs \
           experimental_data/cleaned/Donor_1_01_No_Treatment_1.csv -o experimental_data/pairs

3. Translate the pairs to the fixed simulator target and keep the NK track:

       python -m exp_postprocessing.prepare_nk_observations \
           experimental_data/pairs/Donor_1_01_No_Treatment_1 \
           -o experimental_data/nk_observations_fixed_target.csv --initial-angle-deg -135

   The readme uses `-135`. The script default is `-45`.

4. Plot the translated tracks (optional):

       python -m exp_postprocessing.plot_nk_observations \
           experimental_data/nk_observations_fixed_target.csv -o plot/experimental

5. Build the 50-frame target-centred inputs:

       python -m exp_postprocessing.prepare_experimental_model_data \
           experimental_data/nk_observations_fixed_target.csv \
           -o experimental_data/experimental_model_data.csv --window 50

6. Train the experimental-style checkpoint (default `--n-sim 2000`, `--save NN/experimental`):

       python train_experimental_model.py --observations experimental_data/experimental_model_data.csv \
           --n-sim 2000 --save NN/experimental

7. Infer every pair. **Pass `--checkpoint` explicitly**, because the default is the transformer checkpoint:

       python -m exp_postprocessing.infer_nk_trajectory \
           --checkpoint NN/experimental_final/posterior_flat_experimental_cancer.pt \
           --input experimental_data/experimental_model_data.csv --all-pairs

   This prints a warning for `experimental_final`, because the checkpoint predates the t = 0 sampling fix.
   The code itself recommends retraining.

8. MFPT comparison: `python -m exp_postprocessing.compare_experimental_mfpt --help`.

## C. Single-target models (older)

    python myNPE.py -n 10000 -e 200 -f linear -s NN/linear_test       # linear field, MAF
    python myNPE.py -n 10000 -e 200 -f cancer -s NN/cancer_test       # cancer field, MAF

Flags (verified): `-n` simulations, `-e` evaluation draws, `-l` load a checkpoint, `-s` save,
`-t` transformer, `-f` field (`linear` or `cancer`), `--mfpt-repeats`, `-o` evaluation CSV.
The VS Code launch configuration runs `myNPE.py -n 10 -e 10 -s NN/`. See `08` for its working-directory issue.

## D. Tests

    python -m pytest test                # not run during the 2026-11-29 scan

## E. Benchmarks added on 2026-11-29

    python manuscript/crb_analysis.py    # roughly 290k simulated walks; uses all CPU cores. See 09

Run time was not recorded. It completed within a single session on 16 cores. Writes `manuscript/crb_results.json`.
