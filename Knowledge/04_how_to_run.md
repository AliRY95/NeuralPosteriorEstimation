# 04 How to run things

> Agent note: may be wrong or outdated; check the source and edit freely. Last checked: 2026-11-29.

Use `../myEnv/bin/python` (Python 3.12) from the repository root. The readme has the full command list. The essentials:

    python -m pytest test                              # about 2 minutes
    python information_limits.py                       # exact floor and bound -> data/information_limits.json
    python information_limits.py speed --scenes 800    # what the speed says about target_L -> data/speed_information.json
    python speed_artifact.py                           # a network that uses it -> data/speed_artifact.json
    python plot_inferred_vs_true.py [--noise 0.01] [--cells]   # figures -> plot/inferred_vs_true/
    ./run_gnn_comparison.sh 1 2                        # graph against summaries, 1 % position noise, several hours on a CPU
    python train_gnn_comparison.py evaluate            # score whatever is trained -> data/gnn_comparison_noise0.01.json
    VARIANT=without_speed ./run_gnn_comparison.sh 1    # the same without inferring s
    ./run_cell_graph.sh 1 2                            # cell graph, 1 % position noise, a few hours on a CPU
    NOISE=0 ./run_gnn_comparison.sh 1 2                # the same without noise (also NOISE=0 ./run_cell_graph.sh)
    python -m exp_postprocessing.check_tracks experimental_data/cleaned/*.csv     # do tracks resemble the model?
    python manuscript/make_tables.py                   # numbers for the manuscript
    (cd manuscript && latexmk -pdf methodology.tex)    # needs the previous step
    python train_multitarget_model.py --help           # the main posterior, with sbi's own training loop
    python -m test.validate_multitarget                # RMSE and coverage of a checkpoint

- **Long runs:** `run_gnn_comparison.sh` saves after every epoch and can be interrupted. Start it outside the editor with
  `systemd-run --user --unit=gnn-comparison --working-directory="$PWD" "$PWD/run_gnn_comparison.sh" 1 2`. Copy the code first if
  you want to edit while it runs: later steps read the files again.
- **GPU:** see `08` before using it.
- **Experimental pipeline:** use `--min-track-length 8` to reproduce the existing files. Run `check_tracks` before any inference (`08`).
