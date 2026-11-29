#!/usr/bin/env python3
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sbi.utils import BoxUniform

from simulator import simulation_rngs, simulator_trajectory, theta_dict_from_params
from simulator_trajectory import mean_first_passage_time

def eval_accuracy_trajectory(
    N: int,
    sim_cfg: dict,
    prior: BoxUniform,
    posterior,
    out_csv: str = "data/accuracy_results.csv",
    flatten: bool = False,
    eval_mfpt: bool = True,
    mfpt_capture_radius: float | None = None,
    mfpt_n_repeats: int = 50,
    plot_dir: str = "plot",
    simulation_rng: np.random.Generator | None = None,
) -> None:
    """
    Evaluate the trained posterior on synthetic or CSV-generated data.

    For each test case:
      - Simulate trajectory from sampled true parameters.
      - Condition posterior on trajectory.
      - Draw posterior samples, compute mean and std as estimates.

    Prints MAE, RMSE, and Bias for each parameter.
    Saves CSV with true, estimated mean, and std for each test case.

    CSV columns: true_param_0, ..., true_param_D, est_param_0, ..., est_param_D, std_param_0, ..., std_param_D
    
    Args:
        flatten: If True, flatten trajectories for basic MAF; if False, keep sequences for transformer
        eval_mfpt: If True (default; cancer field only), also compare Mean First Passage Time
            (MFPT) to the target between walkers simulated from true vs. estimated parameters.
            Automatically skipped (with a message) for non-cancer fields.
        mfpt_capture_radius: Distance to the target counted as "arrival". If None (default),
            each true/estimated theta uses its own exact adaptive-speed stopping radius
            (see simulator_trajectory.cancer_stopping_radius).
        mfpt_n_repeats: Number of walkers simulated per test case to estimate each MFPT.
        plot_dir: Directory for generated plots.
        simulation_rng: Random stream for held-out simulations. Defaults to a
            stream distinct from the training stream derived from sim_cfg's seed.
    """
    field_type = sim_cfg.get("field_type", "linear")
    do_mfpt = eval_mfpt and field_type == "cancer"
    if eval_mfpt and not do_mfpt:
        print(f"[MFPT] Skipped: eval_mfpt requires field_type='cancer' (got '{field_type}').")

    # Sample true parameters and simulate trajectories
    theta_true = prior.sample((N,))  # [N, D]
    if simulation_rng is None:
        _, simulation_rng = simulation_rngs(sim_cfg.get("seed"))
    x = simulator_trajectory(theta_true, sim_cfg, rng=simulation_rng)  # [N, seq_len, features]

    est_mean, est_std, err = [], [], []
    mfpt_true, mfpt_est, arrival_true, arrival_est = [], [], [], []
    radius_true, radius_est = [], []
    sem_true, sem_est = [], []
    for i in range(N):
        # Prepare observation for posterior conditioning
        if flatten:
            # Basic MAF: flatten to 1D
            x_o = x[i].flatten().unsqueeze(0)  # [1, seq_len*features]
        else:
            # Transformer: add batch dimension
            x_o = x[i].unsqueeze(0)  # [1, seq_len, features]
        samples = posterior.sample(torch.Size([100]), x_o)  # [100, 1, D] or [100, D]
        samples = samples.squeeze(1) if samples.ndim == 3 else samples  # [100, D]
        mean = samples.mean(dim=0)
        std = samples.std(dim=0)

        est_mean.append(mean)
        est_std.append(std)
        err.append(mean - theta_true[i])

        if do_mfpt:
            true_result = mean_first_passage_time(
                theta_dict_from_params(theta_true[i], field_type),
                sim_cfg,
                mfpt_capture_radius,
                mfpt_n_repeats,
                rng=np.random.default_rng(1_000_000 + i),
            )
            est_result = mean_first_passage_time(
                theta_dict_from_params(mean, field_type),
                sim_cfg,
                mfpt_capture_radius,
                mfpt_n_repeats,
                rng=np.random.default_rng(2_000_000 + i),
            )
            mfpt_true.append(true_result["mfpt_capped"])
            mfpt_est.append(est_result["mfpt_capped"])
            arrival_true.append(true_result["arrival_fraction"])
            arrival_est.append(est_result["arrival_fraction"])
            radius_true.append(true_result["capture_radius"])
            radius_est.append(est_result["capture_radius"])
            sem_true.append(true_result["mfpt_capped_sem"])
            sem_est.append(est_result["mfpt_capped_sem"])

    err = torch.stack(err, dim=0)  # [N, D]
    mae = err.abs().mean(dim=0)    # [D]
    rmse = torch.sqrt((err**2).mean(dim=0))  # [D]
    bias = err.mean(dim=0)         # [D]

    # Print metrics for each parameter
    n_params = theta_true.shape[1]
    print("\nPosterior accuracy on synthetic trajectories:")
    print(f"Test cases: {N}")
    print(f"{'Param':<8} {'MAE':>12} {'RMSE':>12} {'Bias':>12}")
    print(f"{'-'*8} {'-'*12} {'-'*12} {'-'*12}")
    for j in range(n_params):
        print(
            f"{j:<8} "
            f"{mae[j].item():>12.4f} "
            f"{rmse[j].item():>12.4f} "
            f"{bias[j].item():>12.4f}"
        )

    if do_mfpt:
        mfpt_err = np.array(mfpt_est) - np.array(mfpt_true)
        mfpt_mae = float(np.mean(np.abs(mfpt_err)))
        mfpt_rmse = float(np.sqrt(np.mean(mfpt_err**2)))
        mfpt_bias = float(np.mean(mfpt_err))
        all_radii = radius_true + radius_est
        print(
            f"\nMFPT accuracy (capture_radius={np.mean(all_radii):.4g} "
            f"[{np.min(all_radii):.4g}, {np.max(all_radii):.4g}], n_repeats={mfpt_n_repeats}):"
        )
        print(f"{'MAE':>12} {'RMSE':>12} {'Bias':>12}")
        print(f"{mfpt_mae:>12.4f} {mfpt_rmse:>12.4f} {mfpt_bias:>12.4f}")
        print(
            f"Mean arrival fraction: true={np.mean(arrival_true):.2f}, "
            f"est={np.mean(arrival_est):.2f} (walkers reaching target within T_max)"
        )

    # Write CSV with true, estimated mean, and std values for each test case
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        # Header: true params, estimated means, estimated stds
        header = (
            [f"true_param_{j}" for j in range(n_params)] +
            [f"est_param_{j}" for j in range(n_params)] +
            [f"std_param_{j}" for j in range(n_params)]
        )
        if do_mfpt:
            header += ["true_mfpt", "est_mfpt", "true_arrival_frac", "est_arrival_frac", "true_capture_radius", "est_capture_radius", "true_mfpt_sem", "est_mfpt_sem"]
        writer.writerow(header)
        for idx, (t, e, s) in enumerate(zip(theta_true, est_mean, est_std)):
            row = (
                [float(t[j]) for j in range(n_params)] +
                [float(e[j]) for j in range(n_params)] +
                [float(s[j]) for j in range(n_params)]
            )
            if do_mfpt:
                row += [mfpt_true[idx], mfpt_est[idx], arrival_true[idx], arrival_est[idx], radius_true[idx], radius_est[idx], sem_true[idx], sem_est[idx]]
            writer.writerow(row)
    print(f"Saved true/estimated values to {out_csv}")

    # Plot accuracy results
    plot_accuracy_results(out_csv, theta_true, est_mean, est_std, n_params, plot_dir=plot_dir)
    if do_mfpt:
        plot_mfpt_results(out_csv, mfpt_true, mfpt_est, sem_est, plot_dir=plot_dir)


def plot_accuracy_results(
    csv_path: str, theta_true, est_mean, est_std, n_params: int, *, plot_dir: str = "plot"
):
    """
    Plot true vs estimated parameter values with uncertainty bands.
    Creates one plot per parameter and saves independently.
    
    Args:
        csv_path: Path to the CSV file (retained for API compatibility).
        theta_true: Tensor of true parameter values [N, n_params]
        est_mean: List of estimated means [N tensors of shape [n_params]]
        est_std: List of estimated stds [N tensors of shape [n_params]]
        n_params: Number of parameters
    """
    output_dir = Path(plot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert to numpy arrays
    true_np = theta_true.detach().cpu().numpy()  # [N, n_params]
    est_mean_np = torch.stack(est_mean).detach().cpu().numpy()  # [N, n_params]
    est_std_np = torch.stack(est_std).detach().cpu().numpy()  # [N, n_params]
    
    param_names = [r"$\kappa$", r"$d_\tau$"] if n_params == 2 else [rf"$\theta_{{{j}}}$" for j in range(n_params)]
    param_file_names = ["kappa", "d_tau"] if n_params == 2 else [f"param_{j}" for j in range(n_params)]
    
    for j in range(n_params):
        true_j = true_np[:, j]
        est_j = est_mean_np[:, j]
        std_j = est_std_np[:, j]
        
        # Sort by true values for better visualization
        sort_idx = np.argsort(true_j)
        true_sorted = true_j[sort_idx]
        est_sorted = est_j[sort_idx]
        std_sorted = std_j[sort_idx]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(7, 6))
        
        # Plot true vs estimated
        ax.plot(true_sorted, true_sorted, 'k--', linewidth=1.5, label='Perfect fit', alpha=0.6)
        ax.plot(true_sorted, est_sorted, 'o-', markersize=5, linewidth=1.5, label='Estimated', color='C0')
        
        # Add uncertainty band (±1 std)
        ax.fill_between(
            true_sorted,
            est_sorted - std_sorted,
            est_sorted + std_sorted,
            alpha=0.3,
            color='C0',
            label='±1 std'
        )
        
        ax.set_xlabel(f'True {param_names[j]}', fontsize=12)
        ax.set_ylabel(f'Estimated {param_names[j]}', fontsize=12)
        ax.set_title(f'{param_names[j]}: True vs Estimated', fontsize=14)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Equal aspect for comparison
        ax.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
        
        # Save figure in PDF format (vector format with transparency support)
        output_path = output_dir / f"accuracy_plot_{param_file_names[j]}.pdf"
        plt.savefig(output_path, format='pdf', dpi=150, bbox_inches='tight')
        print(f"Saved plot to {output_path}")
        plt.close(fig)


def plot_mfpt_results(csv_path: str, true_mfpt, est_mfpt, est_mfpt_sem, *, plot_dir: str = "plot"):
    """
    Plot true vs estimated Mean First Passage Time (MFPT) with an uncertainty band.
    Mirrors plot_accuracy_results's style; saved in plot_dir.

    Args:
        csv_path: Path to the CSV file (retained for API compatibility).
        true_mfpt: True MFPT (mfpt_capped) values, one per test case
        est_mfpt: Estimated MFPT (mfpt_capped) values, one per test case
        est_mfpt_sem: Standard error of each est_mfpt value (over n_repeats walkers)
    """
    output_dir = Path(plot_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    true_np = np.asarray(true_mfpt, dtype=float)
    est_np = np.asarray(est_mfpt, dtype=float)
    sem_np = np.asarray(est_mfpt_sem, dtype=float)

    # Sort by true values for better visualization
    sort_idx = np.argsort(true_np)
    true_sorted = true_np[sort_idx]
    est_sorted = est_np[sort_idx]
    sem_sorted = sem_np[sort_idx]

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(true_sorted, true_sorted, 'k--', linewidth=1.5, label='Perfect fit', alpha=0.6)
    ax.plot(true_sorted, est_sorted, 'o-', markersize=5, linewidth=1.5, label='Estimated', color='C0')

    # Add uncertainty band (±1 SEM, i.e. Monte Carlo precision of the estimate)
    ax.fill_between(
        true_sorted,
        est_sorted - sem_sorted,
        est_sorted + sem_sorted,
        alpha=0.3,
        color='C0',
        label='±1 SEM'
    )

    ax.set_xlabel('True MFPT', fontsize=12)
    ax.set_ylabel('Estimated MFPT', fontsize=12)
    ax.set_title('MFPT: True vs Estimated', fontsize=14)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()

    output_path = output_dir / "accuracy_plot_mfpt.pdf"
    plt.savefig(output_path, format='pdf', dpi=150, bbox_inches='tight')
    print(f"Saved plot to {output_path}")
    plt.close(fig)