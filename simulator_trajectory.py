from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import k1e, kv

# Distance from a target, in units of its decay length, at which a walker stops moving.
SLOW_DOWN_RADIUS = 1e-4
_LINEAR_SLOPE = 0.01
_FIELD_CORE_RADIUS = np.sqrt(1e-5)
# Below this magnitude the Bessel gradient is about to underflow to zero.
_GRADIENT_UNDERFLOW = 1e-290


@dataclass(frozen=True, slots=True)
class Target:
    """A stationary chemoattractant source. ``length`` overrides the shared target_L."""

    x: float
    y: float
    strength: float
    length: float | None = None


def _targets_from_config(config: dict) -> tuple[Target, ...]:
    """Resolve the multi-target format or the legacy single-target keys."""
    if "targets" in config:
        entries = config["targets"]
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError("targets must be a non-empty list of target dictionaries")
        targets_list = []
        for entry in entries:
            if not isinstance(entry, dict) or "x" not in entry or "y" not in entry:
                raise ValueError("each target must be a dictionary with x and y coordinates")
            strength = entry.get("Q", config.get("target_Q"))
            if strength is None:
                raise ValueError("each target needs Q or a shared target_Q")
            length = entry.get("L")
            targets_list.append(
                Target(
                    float(entry["x"]),
                    float(entry["y"]),
                    float(strength),
                    None if length is None else float(length),
                )
            )
        targets = tuple(targets_list)
    else:
        targets = (
            Target(
                float(config["target_x0"]),
                float(config["target_y0"]),
                float(config["target_Q"]),
            ),
        )
    for target in targets:
        if not np.isfinite([target.x, target.y, target.strength]).all() or target.strength <= 0:
            raise ValueError(
                "target coordinates must be finite and target strength must be positive"
            )
    return targets


def _cancer_parameter(theta: dict, config: dict, length: float | None = None) -> float:
    """Field parameter p of a source: from its own length, or from the shared target_L."""
    mode = config.get("target_L_mode", "legacy")
    value = float(theta["target_L"] if length is None else length)
    if mode == "direct":
        parameter = value
    elif mode == "physical_length":
        if not np.isfinite(value) or value <= 0:
            raise ValueError("physical target length must be finite and positive")
        parameter = 1.0 / value**2
    elif mode == "legacy":
        parameter = 10.0 ** (-value)
    else:
        raise ValueError("target_L_mode must be 'direct', 'physical_length' or 'legacy'")
    if not np.isfinite(parameter) or parameter <= 0:
        raise ValueError("cancer field parameter must be finite and positive")
    return parameter


def _source_parameters(theta: dict, config: dict, targets: Sequence[Target]) -> tuple[float, ...]:
    return tuple(_cancer_parameter(theta, config, target.length) for target in targets)


def _per_target(parameter: float | Sequence[float], targets: Sequence[Target]) -> Sequence[float]:
    return [parameter] * len(targets) if np.isscalar(parameter) else parameter


################################################################################
# Trajectory class
################################################################################
@dataclass(slots=True)
class Trajectory:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    segment_angles: np.ndarray

    @staticmethod
    def _segment_angles(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if x.size < 2:
            return np.empty(0)
        dx = np.diff(x)
        dy = np.diff(y)
        return np.arctan2(dy, dx)

    def interpolate_to_integers(self, T_max: float) -> Trajectory:
        M = int(np.floor(T_max))
        t_int = np.arange(1.0, M + 1, 1.0)
        x_int = np.empty_like(t_int)
        y_int = np.empty_like(t_int)

        j = 0
        for i, ti in enumerate(t_int):
            while j < self.t.size - 1 and self.t[j + 1] < ti:
                j += 1

            if j >= self.t.size - 1:
                x_int[i] = self.x[-1]
                y_int[i] = self.y[-1]
            else:
                t0, t1 = self.t[j], self.t[j + 1]
                x0, x1 = self.x[j], self.x[j + 1]
                y0, y1 = self.y[j], self.y[j + 1]
                alpha = (ti - t0) / (t1 - t0)
                x_int[i] = (1.0 - alpha) * x0 + alpha * x1
                y_int[i] = (1.0 - alpha) * y0 + alpha * y1

        angles_int = self._segment_angles(x_int, y_int)
        return Trajectory(t=t_int, x=x_int, y=y_int, segment_angles=angles_int)


################################################################################
# Chemoattractant fields
################################################################################
def linear_field(x: float, y: float) -> float:
    """Simple linear chemoattractant field C(x, y) = 0.01 x."""
    return _LINEAR_SLOPE * x


def cancer_field(x: float, y: float, x0: float, y0: float, Q: float, lmbda: float) -> float:
    """
    Concentration of one stationary source at (x0, y0): Q / (2 pi) * K0(sqrt(lmbda) * r).

    K0 diverges at the source, so the value is capped at its level on a small core radius. A larger
    lmbda means faster decay. Walkers use the gradient; only plots use the concentration.
    """
    r = max(np.hypot(x - x0, y - y0), _FIELD_CORE_RADIUS)
    return Q / (2.0 * np.pi) * kv(0, np.sqrt(lmbda) * r)


def cancer_field_gradient(
    x: float, y: float, x0: float, y0: float, Q: float, lmbda: float
) -> tuple[float, float]:
    """Gradient of :func:`cancer_field`; undefined exactly at the source."""
    r_squared = (x - x0) ** 2 + (y - y0) ** 2
    r = np.sqrt(r_squared)
    if r == 0:
        raise ValueError("cancer field gradient is undefined at a target center")
    arg = np.sqrt(lmbda) * r
    grad = -Q / (2.0 * np.pi) * np.sqrt(lmbda) * kv(1, arg)
    # Gradient components
    return grad * (x - x0) / r, grad * (y - y0) / r


def cancer_fields(
    x: float, y: float, targets: Sequence[Target], parameter: float | Sequence[float]
) -> float:
    """Sum the concentration of stationary sources with a shared parameter or one for each."""
    return sum(
        cancer_field(x, y, target.x, target.y, target.strength, p)
        for target, p in zip(targets, _per_target(parameter, targets), strict=True)
    )


def cancer_fields_gradient(
    x: float, y: float, targets: Sequence[Target], parameter: float | Sequence[float]
) -> tuple[float, float]:
    """Sum the source gradients; undefined exactly at any source center."""
    gradients = [
        cancer_field_gradient(x, y, target.x, target.y, target.strength, p)
        for target, p in zip(targets, _per_target(parameter, targets), strict=True)
    ]
    return sum(g[0] for g in gradients), sum(g[1] for g in gradients)


def _distant_gradient_direction(
    x: float, y: float, targets: Sequence[Target], parameter: float | Sequence[float]
) -> tuple[float, float]:
    """Direction of the summed gradient where the gradient itself underflows to zero.

    The common factor exp(-smallest argument) is dropped, which leaves the direction unchanged.
    """
    offsets = np.array([(target.x - x, target.y - y) for target in targets])
    distances = np.hypot(offsets[:, 0], offsets[:, 1])
    roots = np.sqrt(_per_target(parameter, targets))
    arguments = roots * distances
    weights = np.array([target.strength for target in targets]) * roots * k1e(arguments)
    weights *= np.exp(arguments.min() - arguments)
    direction = (weights / distances) @ offsets
    return float(direction[0]), float(direction[1])


################################################################################
# Simulation functions
################################################################################
# Codling-style correlated random walk simulator
def simulate_codling_walk(
    theta: dict,
    config: dict,
    rng: np.random.Generator | None = None,
) -> Trajectory:
    """
    theta keys:
    - kappa (float): concentration parameter of von Mises turn angle distribution
    - d_tau (float): chemo sensitivity parameter for biasing turn angles
    - target_L (float): cancer-field parameter, interpreted according to target_L_mode

    config keys:
    - T_max (float): total simulation horizon (time units). Default: 100.0
    - field_type (str): chemo-attractant field type. Default: linear field 0.01·x
    - targets: list of {"x", "y", "Q", "L"} stationary sources; Q can fall back to target_Q and L to
      theta["target_L"]. L is interpreted according to target_L_mode.
      If omitted, use the legacy target_x0, target_y0 and target_Q keys.
    - target_L_mode: "direct", "physical_length", or "legacy" (default).
    - turn_bias_mode: "wrapped" or "legacy" (default).
    - s (float): speed (distance units per time unit). In the cancer field the walker slows down
      and stops close to a target; in the linear field the speed is constant. Default: 1.0
    - slow_down_radius (float): distance from a target, in units of its decay length, at which the
      walker stops. The default is so small that the slow-down is below 0.01% at one decay length.
    - lambda_ (float): Poisson turn rate λ (events per unit time). Default: 0.5
    - theta_init (float|None): initial heading in radians; None draws uniformly.
    - seed (int|None): RNG seed for reproducible trajectory. Default: None
    """
    # extract parameters from dicts
    kappa = float(theta["kappa"])
    d_tau = float(theta["d_tau"])

    s = float(config.get("s", 1.0))
    lambda_ = float(config.get("lambda_", config.get("lambda", 0.5)))
    T_max = float(config.get("T_max", 100.0))
    field_type = config.get("field_type", "linear")
    turn_bias_mode = config.get("turn_bias_mode", "legacy")
    if turn_bias_mode not in ("legacy", "wrapped"):
        raise ValueError("turn_bias_mode must be 'legacy' or 'wrapped'")
    theta_init = config.get("theta_init")
    slow_down_radius = float(config.get("slow_down_radius", SLOW_DOWN_RADIUS))
    if not slow_down_radius > 0:
        raise ValueError("slow_down_radius must be positive")
    if not np.isfinite([kappa, d_tau, s, lambda_, T_max]).all():
        raise ValueError("simulation parameters must be finite")
    if kappa < 0 or s < 0 or lambda_ <= 0 or T_max < 0:
        raise ValueError(
            "kappa and speed must be nonnegative; turn rate positive; T_max nonnegative"
        )
    if rng is None:
        rng = np.random.default_rng(config.get("seed"))

    if field_type == "cancer":
        targets = _targets_from_config(config)
        parameters = _source_parameters(theta, config, targets)

        def gradC(x, y):
            return cancer_fields_gradient(x, y, targets, parameters)

        max_grad = max(
            target.strength / (2.0 * np.pi) * np.sqrt(p) * kv(1, slow_down_radius)
            for target, p in zip(targets, parameters, strict=True)
        )
    elif field_type == "linear":
        targets = ()

        def gradC(x, y):
            return _LINEAR_SLOPE, 0.0

        max_grad = np.inf  # no target, so no slow-down near one
    else:
        raise ValueError(f"Unknown field_type: {field_type!r}")

    t = 0.0
    x = float(config.get("initial_x", 0.0))
    y = float(config.get("initial_y", 0.0))
    if not np.isfinite([x, y]).all() or (theta_init is not None and not np.isfinite(theta_init)):
        raise ValueError("initial position and heading must be finite")
    heading = float(theta_init) if theta_init is not None else rng.uniform(0.0, 2.0 * np.pi)

    t_raw = [t]
    x_raw = [x]
    y_raw = [y]
    segment_angles = []

    while t < T_max:
        dt = rng.exponential(1.0 / lambda_)

        # Compute gradient for chemotaxis and adaptive speed
        at_source = any(x == target.x and y == target.y for target in targets)
        if at_source:
            dCdx, dCdy, grad_mag = 0.0, 0.0, np.inf
        else:
            dCdx, dCdy = gradC(x, y)
            grad_mag = np.hypot(dCdx, dCdy)
            if targets and grad_mag < _GRADIENT_UNDERFLOW:
                dCdx, dCdy = _distant_gradient_direction(x, y, targets, parameters)

        # Adaptive speed: the walker slows down as the gradient approaches its threshold next to
        # a target, and stops beyond it.
        current_speed = 0.0 if grad_mag > max_grad else np.exp(-grad_mag / max_grad) * s

        theta_pref = heading if dCdx == 0.0 and dCdy == 0.0 else np.arctan2(dCdy, dCdx)

        heading_difference = heading - theta_pref
        if turn_bias_mode == "wrapped":
            heading_difference = np.arctan2(np.sin(heading_difference), np.cos(heading_difference))
        mu = -d_tau * heading_difference
        delta_theta = rng.vonmises(mu, kappa)
        heading += delta_theta

        x_new = x + current_speed * dt * np.cos(heading)
        y_new = y + current_speed * dt * np.sin(heading)
        segment_angles.append(np.arctan2(y_new - y, x_new - x))
        x, y = x_new, y_new
        t += dt

        t_raw.append(t)
        x_raw.append(x)
        y_raw.append(y)

    return Trajectory(
        t=np.array(t_raw),
        x=np.array(x_raw),
        y=np.array(y_raw),
        segment_angles=np.array(segment_angles),
    )


# Simulate a population of walkers using theta/config dictionaries.
def simulate_population(
    theta: dict,
    config: dict,
    rng: np.random.Generator | None = None,
) -> Sequence[Trajectory]:
    """
    theta keys:
    - kappa (float): concentration parameter of von Mises turn angle distribution
    - d_tau (float): chemo sensitivity parameter for biasing turn angles
    - target_L (float): cancer-field parameter, interpreted according to target_L_mode

    config keys:
    - N_pop (int): number of walkers. Default: 1
    - T_max (float): total simulation horizon (time units). Default: 100.0
    - field_type (str): chemo-attractant field type. Default: linear field 0.01·x
    - targets: list of stationary cancer sources, or legacy target_x0/target_y0/target_Q.
    - s (float): speed (distance units per time unit), see simulate_codling_walk. Default: 1.0
    - lambda_ (float): Poisson turn rate λ (events per unit time). Default: 0.5
    - theta_init (float|None): initial heading in radians; None draws uniformly.
    - seed (int|None): RNG seed for reproducible trajectory. Default: None
    """
    N_pop = int(config.get("N_pop", 1))
    if N_pop < 1:
        raise ValueError("N_pop must be positive")

    trajectories = []
    base_seed = config.get("seed")
    for i in range(N_pop):
        local_rng = (
            rng
            if rng is not None
            else np.random.default_rng(None if base_seed is None else int(base_seed) + i)
        )
        traj = simulate_codling_walk(theta=theta, config=config, rng=local_rng)
        trajectories.append(traj)

    return trajectories


################################################################################
# First passage time analysis
################################################################################
def first_passage_time(
    traj: Trajectory,
    x0: float,
    y0: float,
    capture_radius: float,
) -> float | None:
    """First contact with one target along the piecewise-linear path."""
    hit = first_target_passage_time(traj, [(x0, y0)], capture_radius)
    return None if hit is None else hit[0]


def first_target_passage_time(
    traj: Trajectory,
    targets: Sequence[tuple[float, float]],
    capture_radius: float,
    *,
    horizon: float | None = None,
) -> tuple[float, int] | None:
    """Return first contact time and target index, or None if no contact occurs.

    Contacts between recorded turn points are interpolated. Ties are resolved
    by target order. An optional horizon excludes the simulator's final
    overshooting segment beyond the requested simulation time.
    """
    if not np.isfinite(capture_radius) or capture_radius < 0:
        raise ValueError("capture_radius must be finite and nonnegative")
    if horizon is not None and not np.isfinite(horizon):
        raise ValueError("horizon must be finite")
    centers = np.asarray(targets, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 2 or not len(centers):
        raise ValueError("targets must contain at least one (x, y) coordinate")
    if not np.isfinite(centers).all():
        raise ValueError("target coordinates must be finite")
    if not (len(traj.t) == len(traj.x) == len(traj.y)) or not len(traj.t):
        raise ValueError("trajectory coordinates and times must be nonempty and aligned")
    if not all(np.isfinite(values).all() for values in (traj.t, traj.x, traj.y)):
        raise ValueError("trajectory coordinates and times must be finite")
    if horizon is not None and traj.t[0] > horizon:
        return None

    start = np.array([traj.x[0], traj.y[0]])
    initial_hits = np.flatnonzero(np.linalg.norm(centers - start, axis=1) <= capture_radius)
    if initial_hits.size:
        return float(traj.t[0]), int(initial_hits[0])

    for i in range(len(traj.t) - 1):
        t0, t1 = float(traj.t[i]), float(traj.t[i + 1])
        if t1 <= t0:
            raise ValueError("trajectory times must be strictly increasing")
        if horizon is not None and t0 >= horizon:
            break
        start = np.array([traj.x[i], traj.y[i]])
        delta = np.array([traj.x[i + 1], traj.y[i + 1]]) - start
        a = float(delta @ delta)
        if a == 0:
            continue
        relative = start - centers
        b = 2.0 * (relative @ delta)
        c = np.sum(relative * relative, axis=1) - capture_radius**2
        discriminant = b * b - 4.0 * a * c
        valid = discriminant >= 0
        roots = np.full(len(centers), np.inf)
        roots[valid] = (-b[valid] - np.sqrt(discriminant[valid])) / (2.0 * a)
        valid = (roots >= 0) & (roots <= 1)
        if horizon is not None:
            valid &= t0 + roots * (t1 - t0) <= horizon
        if valid.any():
            index = int(np.argmin(np.where(valid, roots, np.inf)))
            return t0 + float(roots[index]) * (t1 - t0), index
    return None


def _stopping_target(config: dict) -> tuple[Target, ...]:
    length = config["targets"][0].get("L") if "targets" in config else None
    return (Target(0.0, 0.0, 1.0, None if length is None else float(length)),)


def cancer_stopping_radius(theta: dict, config: dict) -> float:
    """
    Distance from the target at which simulate_codling_walk's adaptive-speed
    mechanism freezes a walker (current_speed becomes exactly 0), for the given
    theta['target_L'].

    Exact by construction: derived by inverting kv(1, sqrt(L)*r) = kv(1, eps),
    the same threshold simulate_codling_walk compares against for max_grad.
    """
    if "targets" in config and len(config["targets"]) != 1:
        raise ValueError("a single stopping radius is not defined for multiple target fields")
    (parameter,) = _source_parameters(theta, config, _stopping_target(config))
    return float(config.get("slow_down_radius", SLOW_DOWN_RADIUS)) / np.sqrt(parameter)


def mean_first_passage_time(
    theta: dict,
    config: dict,
    capture_radius: float | None = None,
    n_repeats: int = 50,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Simulate walkers and summarize first contact with any configured target.

    Walkers that never reach the target within T_max are censored: they are
    excluded from `mfpt` (mean over arrivals only) but included at T_max in
    `mfpt_capped`, so the latter is always defined even if no walker arrives.

    Args:
        capture_radius: Distance counted as "arrival". If None (default), uses
            cancer_stopping_radius(theta, config) for a single cancer target.
            Multiple targets require an explicit capture radius.

    Returns a dict with keys:
    - mfpt (float): mean first passage time over walkers that arrived (nan if none did)
    - mfpt_capped (float): mean first passage time with non-arrivals capped at T_max
    - mfpt_capped_sem (float): standard error of mfpt_capped across the n_repeats walkers
      (i.e. our Monte Carlo precision on this estimate, not walker-to-walker spread)
    - arrival_fraction (float): fraction of walkers that reached the target
    - capture_radius (float): the capture radius actually used
    - n_repeats (int): number of walkers actually simulated
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive")
    if capture_radius is None:
        if config.get("field_type") != "cancer":
            raise ValueError("capture_radius must be given explicitly for non-cancer fields.")
        capture_radius = cancer_stopping_radius(theta, config)
    if not np.isfinite(capture_radius) or capture_radius < 0:
        raise ValueError("capture_radius must be finite and nonnegative")

    if config.get("field_type") == "cancer" or "targets" in config:
        sources = _targets_from_config(config)
        centers = [(target.x, target.y) for target in sources]
    else:
        centers = [(float(config.get("target_x0", 0.0)), float(config.get("target_y0", 0.0)))]
    T_max = float(config.get("T_max", 100.0))

    local_config = dict(config)
    local_config["N_pop"] = n_repeats
    trajectories = simulate_population(theta=theta, config=local_config, rng=rng)

    arrived, capped = [], []
    for traj in trajectories:
        hit = first_target_passage_time(traj, centers, capture_radius, horizon=T_max)
        fpt = None if hit is None else hit[0]
        capped.append(T_max if fpt is None else fpt)
        if fpt is not None:
            arrived.append(fpt)

    capped_arr = np.asarray(capped, dtype=float)
    sem = float(capped_arr.std(ddof=1) / np.sqrt(capped_arr.size)) if capped_arr.size > 1 else 0.0
    return {
        "mfpt": float(np.mean(arrived)) if arrived else float("nan"),
        "mfpt_capped": float(capped_arr.mean()) if capped_arr.size else float("nan"),
        "mfpt_capped_sem": sem,
        "arrival_fraction": len(arrived) / len(trajectories) if trajectories else 0.0,
        "capture_radius": capture_radius,
        "n_repeats": len(trajectories),
    }


################################################################################
# Plot
################################################################################
# Plot chemo-attractant field
def plot_field(
    field_type: str = "linear",
    theta: dict | None = None,
    config: dict | None = None,
    xlim: tuple[float, float] = (-5, 5),
    ylim: tuple[float, float] = (-5, 5),
    resolution: int = 200,
    out_dir: str | None = None,
    show: bool = False,
    fname_prefix: str = "field",
) -> None:
    """
    Plot the chemo-attractant field as a 2D heatmap with contours.

    Parameters:
    - field_type: "linear" or "cancer"
    - theta: dict with target_L for cancer fields
    - config: target definitions and target_L_mode for cancer fields
    - xlim: x-axis range (min, max)
    - ylim: y-axis range (min, max)
    - resolution: number of grid points along each axis
    - out_dir: directory to save figure; defaults to 'plot' next to this file
    - show: whether to display the figure
    - fname_prefix: filename prefix for saved figure
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    # Prepare output
    plot_dir = Path(out_dir) if out_dir is not None else Path(__file__).parent / "plot"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Create field function
    if field_type == "cancer":
        if theta is None or config is None:
            raise ValueError("theta and config are required for cancer fields")
        targets = _targets_from_config(config)
        parameters = _source_parameters(theta, config, targets)

        def C(x, y):
            return cancer_fields(x, y, targets, parameters)

        def gradC(x, y):
            if any(x == target.x and y == target.y for target in targets):
                return np.nan, np.nan
            return cancer_fields_gradient(x, y, targets, parameters)

        shown = "/".join(f"{p:.3g}" for p in dict.fromkeys(parameters))
        title = f"Cancer Field ({len(targets)} targets, parameter={shown})"
        fname = f"{fname_prefix}_cancer_{len(targets)}targets_p{parameters[0]:.3g}.png"
    elif field_type == "linear":
        targets = ()
        C = linear_field

        def gradC(x, y):
            return _LINEAR_SLOPE, 0.0

        title = "Linear Field (C = 0.01·x)"
        fname = f"{fname_prefix}_linear.png"
    else:
        raise ValueError(f"Unknown field_type: {field_type!r}")

    # Create grid
    x = np.linspace(xlim[0], xlim[1], resolution)
    y = np.linspace(ylim[0], ylim[1], resolution)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)

    # Evaluate field and gradient at each grid point
    U = np.zeros_like(X)  # gradient x-component
    V = np.zeros_like(Y)  # gradient y-component
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = C(X[i, j], Y[i, j])
            dCdx, dCdy = gradC(X[i, j], Y[i, j])
            U[i, j] = dCdx
            V[i, j] = dCdy

    # Plot field and gradient
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # --- Left panel: Field concentration ---
    im1 = ax1.contourf(X, Y, Z, levels=50, cmap="viridis")
    contours1 = ax1.contour(X, Y, Z, levels=10, colors="white", alpha=0.4, linewidths=0.5)
    ax1.clabel(contours1, inline=True, fontsize=8, fmt="%.2e")
    fig.colorbar(im1, ax=ax1, label="Concentration C(x, y)")

    if targets:
        ax1.plot(
            [t.x for t in targets], [t.y for t in targets], "r*", markersize=15, label="Targets"
        )
    ax1.plot(0, 0, "ko", markersize=8, label="Origin (0, 0)")
    ax1.legend(loc="upper left")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_title(f"{title} - Concentration")
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)

    # --- Right panel: Gradient magnitude with quiver ---
    grad_mag = np.sqrt(U**2 + V**2)
    im2 = ax2.contourf(X, Y, grad_mag, levels=50, cmap="plasma")
    fig.colorbar(im2, ax=ax2, label="Gradient Magnitude |∇C|")

    # Quiver plot (subsample for clarity)
    skip = max(1, resolution // 20)
    ax2.quiver(
        X[::skip, ::skip],
        Y[::skip, ::skip],
        U[::skip, ::skip],
        V[::skip, ::skip],
        color="white",
        alpha=0.6,
        scale_units="xy",
        scale=None,
        width=0.003,
    )

    if targets:
        ax2.plot(
            [t.x for t in targets], [t.y for t in targets], "r*", markersize=15, label="Targets"
        )
    ax2.plot(0, 0, "ko", markersize=8, label="Origin (0, 0)")
    ax2.legend(loc="upper left")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_title(f"{title} - Gradient")
    ax2.set_aspect("equal")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = plot_dir / fname
    plt.savefig(out_path, dpi=150)
    print(f"Field plot saved to: {out_path}")

    if show:
        plt.show()
    plt.close()
