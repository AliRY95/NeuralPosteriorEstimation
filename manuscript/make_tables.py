"""Write the numbers and tables of methodology.tex from the result files.

    python manuscript/make_tables.py        # from the repository root

Reads data/information_limits.json, data/speed_information.json, data/gnn_comparison*.json (without
and with position noise, with and without inferring the speed), data/cell_graph.json and the
400-step validation report, and writes manuscript/generated.tex. Reports that do not exist yet are
marked as pending in the manuscript.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = {"kappa": r"$\kappa$", "d_tau": r"$d_\tau$", "target_L": "$L$", "s": "$s$"}
DIGITS = {"kappa": 3, "d_tau": 4, "target_L": 1, "s": 4}
# Widths of the prior box, and the entropy of a Gaussian in units of the logarithm of its SD.
WIDTHS = {"kappa": 3.0, "d_tau": 0.2, "target_L": 79.0, "s": 2.99}
GAUSSIAN = math.sqrt(2 * math.pi * math.e)
SLOW_DOWN_RADIUS = 1e-4
NOISE = 0.01
LONG_REPORT = "NN/multitarget_summary_400/posterior_flat_multi_target_cancer.validation.json"


def number(name: str, value: float) -> str:
    return f"{value:.{DIGITS[name]}f}"


def learned(prior: float, error: float, floor: float) -> str:
    """Share of the variance that the full path explains that an estimator captures, in percent."""
    return f"{100 * (prior**2 - error**2) / (prior**2 - floor**2):.0f}"


def limits_table(limits: dict) -> str:
    rows = []
    for steps, block in limits["steps"].items():
        single, multi = block["by_target_count"]["1"], block["multi_2_5"]
        for name in ("kappa", "d_tau", "target_L"):
            sd = limits["prior_sd"][name]
            bound = block["all"]["cramer_rao_rmse"].get(name)
            cells = [
                steps,
                SYMBOLS[name],
                number(name, sd),
                number(name, bound) if bound else r"---$^{*}$",
            ]
            for part in (single, multi):
                error = part["exact"]["standard_error"][name]
                value = number(name, part["exact"]["rmse"][name])
                cells.append(rf"${value} \pm {number(name, error)}$")
            cells.append(f"{block['all']['exact']['coverage_90'][name]:.3f}")
            rows.append(" & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    return "\n".join(rows[:-1])


def inferred(report: dict) -> list[str]:
    """The inferred parameters of a comparison: without the speed there are three."""
    return [name for name in SYMBOLS if name in report["groups"]["all"]["summary"]["rmse"]]


def noise_label(noise: float) -> str:
    if noise == 0:
        return "none"
    if noise < 0.005:
        return rf"$10^{{{round(math.log10(noise))}}}$"
    return rf"{100 * noise:g}\%"


def speed_table(speed: dict) -> str:
    """Error of L from the speeds of the present simulator, by the error of a measured speed."""
    entry = speed["radii"][f"{SLOW_DOWN_RADIUS:g}"]
    rows = []
    for label, key in [("turns only", "turns")] + [
        (noise_label(noise), f"both {noise:g}") for noise in speed["noise"]
    ]:
        cells = [label]
        for group in ("1 target", "2-5 targets"):
            rmse, error = entry[group]["rmse"][key], entry[group]["standard_error"][key]
            cells.append(rf"${number('target_L', rmse)} \pm {number('target_L', error)}$")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def slow_down_table(speed: dict) -> str:
    """Error of L, from speeds and turns, when the walker stops further away from a target."""
    rows = []
    for radius, entry in speed["radii"].items():
        cells = [f"${float(radius):g}$"]
        for group in ("1 target", "2-5 targets"):
            rmse = entry[group]["rmse"]
            cells += [number("target_L", rmse[f"both {noise:g}"]) for noise in (0.01, 0.05, 0.1)]
        frozen = sum(entry[group]["frozen"] for group in entry)
        total = sum(entry[group]["frozen"] + entry[group]["scenes"] for group in entry)
        cells.append(f"{100 * frozen / total:.1f}")
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def comparison_table(report: dict) -> str:
    labels = {
        "prior_mean_guess": "guess the prior mean",
        "existing_checkpoint": "existing checkpoint (summaries, MAF)",
        "summary": "summaries, NSF",
        "gnn": "graph embedding, NSF",
        "summary_without_noise": "summaries, trained without noise",
        "gnn_without_noise": "graph embedding, trained without noise",
        "exact_path": "exact floor",
    }
    names = inferred(report)
    rows = []
    for group, title in (("single (1)", "one target"), ("multi (2-5)", "2--5 targets")):
        block = report["groups"][group]
        head = rf"\emph{{{title}, {block['scenes']} scenes}}"
        rows.append(rf"\multicolumn{{{len(names) + 2}}}{{l}}{{{head}}} \\")
        for key, label in labels.items():
            if key not in block:
                continue
            entry = block[key]
            values = [
                number(name, entry["rmse"][name]) if name in entry["rmse"] else "---"
                for name in names
            ]
            cover = entry.get("coverage", {})
            shown = " / ".join(f"{100 * cover[name]:.0f}" for name in names if name in cover)
            rows.append(f"{label} & " + " & ".join(values) + f" & {shown or '---'} " + r"\\")
        rows.append(r"\midrule")
    return "\n".join(rows[:-1])


def ratio_table(report: dict) -> str:
    rows = []
    titles = {"single (1)": "one target", "multi (2-5)": "2--5 targets", "all": "all"}
    for group, title in titles.items():
        block = report["groups"][group]
        cells = [
            f"${v[0]:.3f}$ $[{v[1]:.3f}, {v[2]:.3f}]$"
            for v in (block["gnn_over_summary_rmse"][name] for name in inferred(report))
        ]
        rows.append(f"{title} & " + " & ".join(cells) + r" \\")
    return "\n".join(rows)


def long_table(limits: dict, long: dict) -> str:
    exact = limits["steps"]["400"]
    rows = []
    for count, block in exact["by_target_count"].items():
        cells = [count]
        for name in ("kappa", "d_tau", "target_L"):
            cells.append(number(name, long["rmse_by_target_count"][count][name]))
            cells.append(number(name, block["exact"]["rmse"][name]))
        rows.append(" & ".join(cells) + r" \\")
    cells = ["all"]
    for name in ("kappa", "d_tau", "target_L"):
        cells.append(number(name, long["rmse"][name]))
        cells.append(number(name, exact["all"]["exact"]["rmse"][name]))
    rows += [r"\midrule", " & ".join(cells) + r" \\"]
    return "\n".join(rows)


def cell_table(report: dict) -> str:
    rows = []
    for count, block in report["by_nk_count"].items():
        length = block["target_L_several_targets"]
        cells = [count]
        for name in ("kappa", "d_tau"):
            cells += [number(name, block[name]["network"]), number(name, block[name]["floor"])]
        for key in ("prior_mean_guess", "network_one_nk_cell", "floor_one_nk_cell"):
            cells.append(number("target_L", length[key]))
        cells += [number("target_L", length["network"]), number("target_L", length["floor"])]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows)


def np_spread(values: list[float]) -> float:
    """Largest relative difference between training seeds."""
    return max(values) / min(values) - 1


def cell_macros(report: dict) -> dict[str, str]:
    everything = report["all"]
    values = {
        "CellSeeds": str(report["seeds"]),
        "CellTestScenes": str(report["test_scenes"]),
        "CellSpeedError": f"{100 * report['speed_from_longest_step']['median_relative_error']:.3f}",
        "CellCandidates": f"{report['candidates_effective_median']:.0f}",
        "CellCandidatesLow": f"{report['candidates_effective_1_percent']:.0f}",
    }
    names = {"kappa": "Kappa", "d_tau": "Dtau", "target_L_several_targets": "Length"}
    for key, word in names.items():
        block = everything[key]
        digits = "target_L" if word == "Length" else key
        values[f"{word}Cell"] = number(digits, block["network"])
        values[f"{word}CellFloor"] = number(digits, block["floor"])
        values[f"{word}CellExcess"] = f"{100 * (block['network'] / block['floor'] - 1):.0f}"
        values[f"{word}CellLearned"] = learned(
            block["prior_mean_guess"], block["network"], block["floor"]
        )
        values[f"{word}CellCover"] = f"{100 * block['network_coverage']:.0f}"
        values[f"{word}CellFloorCover"] = f"{100 * block['floor_coverage']:.0f}"
    for count, label in (("1", "One"), ("6", "Six")):
        row = report["by_nk_count"][count]["target_L_several_targets"]
        values[f"LengthCell{label}"] = number("target_L", row["network"])
        values[f"LengthCell{label}Floor"] = number("target_L", row["floor"])
        values[f"LengthCell{label}Learned"] = learned(
            row["prior_mean_guess"], row["network"], row["floor"]
        )
    seeds = [
        np_spread(block["network_per_seed"])
        for block in everything.values()
        if "network_per_seed" in block
    ]
    values["CellSeedSpread"] = f"{100 * max(seeds):.1f}"
    one = everything["target_L_one_target"]
    values["LengthOneTargetCell"] = number("target_L", one["network"])
    values["LengthOneTargetFloor"] = number("target_L", one["floor"])
    values["LengthOneTargetPrior"] = number("target_L", one["prior_mean_guess"])
    return values


def comparison_macros(report: dict, prefix: str) -> dict[str, str]:
    """Numbers of a GNN comparison; ``prefix`` separates the variants."""
    seeds = len(report["model_seeds"])
    everything, several = report["groups"]["all"], report["groups"]["multi (2-5)"]
    values = {
        f"{prefix}ComparisonSeeds": "one training seed"
        if seeds == 1
        else f"{seeds} training seeds",
        f"{prefix}ComparisonScenes": str(everything["scenes"]),
    }
    shorts = {"kappa": "Kappa", "d_tau": "Dtau", "target_L": "Length"}
    for model, word in (("summary", "Summary"), ("gnn", "Graph"), ("existing_checkpoint", "Old")):
        if model not in everything:
            continue
        for name, short in shorts.items():
            # With one target nothing about L can be learned, so its share uses 2-5 targets.
            group = several if name == "target_L" else everything
            error, floor = group[model]["rmse"][name], group["exact_path"]["rmse"][name]
            key = f"{prefix}{short}{word}"
            values[key] = number(name, error)
            values[f"{key}Excess"] = f"{100 * (error / floor - 1):.0f}"
            values[f"{key}Gain"] = f"{100 * (1 - floor / error):.0f}"
            values[f"{key}Learned"] = learned(group["prior_mean_guess"]["rmse"][name], error, floor)
            values[f"{key}Cover"] = f"{group[model]['coverage'][name]:.2f}"
        if "mean_log_prob" in everything[model]:
            # How far the log probability is above that of the prior, in nats.
            volume = math.prod(WIDTHS[name] for name in inferred(report))
            total = everything[model]["mean_log_prob"] + math.log(volume)
            values[f"{prefix}Total{word}Nats"] = f"{total:.1f}"
        if "s" in everything[model]["rmse"]:
            # The share of it due to s, judged from the width of its posterior.
            width = everything[model]["rmse"]["s"] * GAUSSIAN
            values[f"{prefix}Speed{word}Nats"] = f"{math.log(WIDTHS['s'] / width):.1f}"
            values[f"{prefix}Speed{word}"] = number("s", everything[model]["rmse"]["s"])
            values[f"{prefix}Speed{word}Cover"] = f"{everything[model]['coverage']['s']:.2f}"
    for model, word in (("summary", "Summary"), ("gnn", "Graph")):
        runs = [v for k, v in report["training"].items() if k.startswith(model)]
        values[f"{prefix}Parameters{word}"] = f"{runs[0]['parameters']:,}".replace(",", r"\,")
        minutes = sum(run["train_seconds"] for run in runs) / len(runs) / 60
        values[f"{prefix}Minutes{word}"] = f"{minutes:.0f}"
    gain, error = everything["gnn_minus_summary_log_prob"]
    values[f"{prefix}LogProbGain"] = rf"{gain:+.2f} \pm {error:.2f}"
    # Largest relative difference between training seeds, over the networks and parameters.
    spreads = [
        np_spread(everything[model]["rmse_per_seed"][name])
        for model in ("summary", "gnn")
        for name in shorts
        if seeds > 1
    ]
    values[f"{prefix}SeedSpread"] = f"{100 * max(spreads):.1f}" if spreads else "---"
    for name, short in shorts.items():
        for group, word in ((everything, "All"), (several, "Multi")):
            ratio, low, high = group["gnn_over_summary_rmse"][name]
            values[f"{prefix}{short}Ratio{word}"] = f"{ratio:.3f}"
            values[f"{prefix}{short}Ratio{word}Range"] = f"[{low:.3f}, {high:.3f}]"
    return values


def macros(limits: dict, report: dict | None, long: dict) -> dict[str, str]:
    values: dict[str, str] = {}
    words = {"50": "Short", "400": "Long"}
    for steps, word in words.items():
        block = limits["steps"][steps]
        values[f"Turns{word}"] = f"{block['all']['mean_turns']:.0f}"
        values[f"LimitScenes{word}"] = str(block["all"]["scenes"])
        for name, short in (("kappa", "Kappa"), ("d_tau", "Dtau")):
            values[f"{short}Bound{word}"] = number(name, block["all"]["cramer_rao_rmse"][name])
            values[f"{short}Floor{word}"] = number(name, block["all"]["exact"]["rmse"][name])
        values[f"LengthFloorSingle{word}"] = number(
            "target_L", block["by_target_count"]["1"]["exact"]["rmse"]["target_L"]
        )
        values[f"LengthFloorMulti{word}"] = number(
            "target_L", block["multi_2_5"]["exact"]["rmse"]["target_L"]
        )
        for name, short in (("kappa", "Kappa"), ("d_tau", "Dtau")):
            change = (
                1
                - block["all"]["exact_known_L"]["rmse"][name] / block["all"]["exact"]["rmse"][name]
            )
            values[f"{short}KnownGain{word}"] = f"{100 * max(change, 0):.1f}"
    for steps, word in (("100", "Hundred"), ("200", "TwoHundred")):
        exact = limits["steps"][steps]["all"]
        values[f"MoreTurns{word}"] = f"{exact['mean_turns']:.0f}"
        values["LimitScenesExtra"] = str(exact["scenes"])
        for name, short in (("kappa", "Kappa"), ("d_tau", "Dtau")):
            values[f"{short}MoreTurns{word}"] = number(name, exact["exact"]["rmse"][name])
    exact = limits["steps"]["400"]
    for name, short in (("kappa", "Kappa"), ("d_tau", "Dtau"), ("target_L", "Length")):
        floor = exact["all"]["exact"]["rmse"][name]
        values[f"{short}Long"] = number(name, long["rmse"][name])
        values[f"{short}LongExcess"] = f"{100 * (long['rmse'][name] / floor - 1):.0f}"
        share_floor, share_error = floor, long["rmse"][name]
        if name == "target_L":
            # Errors of the rows with 2-5 targets, averaged over the (equally many) scenes of each.
            several = [long["rmse_by_target_count"][str(count)][name] for count in range(2, 6)]
            share_error = (sum(value**2 for value in several) / len(several)) ** 0.5
            share_floor = exact["multi_2_5"]["exact"]["rmse"][name]
        prior = limits["prior_sd"][name]
        values[f"{short}LongLearned"] = learned(prior, share_error, share_floor)
    for name, short in (("kappa", "Kappa"), ("d_tau", "Dtau")):
        floors = [limits["steps"][s]["all"]["exact"]["rmse"][name] for s in ("50", "400")]
        values[f"{short}LongerGain"] = f"{100 * (1 - floors[1] / floors[0]):.0f}"
    if report:
        values |= comparison_macros(report, "")
    return values


def load(name: str) -> dict | None:
    path = ROOT / "data" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    limits = load("information_limits")
    long = json.loads((ROOT / LONG_REPORT).read_text())
    report, cells = load("gnn_comparison"), load("cell_graph")
    # Prefix of the macros and tables of every GNN comparison: noise-free, and with position noise
    # (with and without inferring the speed).
    comparisons = {
        "": report,
        "Noise": load(f"gnn_comparison_noise{NOISE:g}"),
        "NoiseNoSpeed": load(f"gnn_comparison_noise{NOISE:g}_without_speed"),
    }
    tables = {"LimitsRows": limits_table(limits), "LongRows": long_table(limits, long)}
    values = macros(limits, report, long)
    speed = load("speed_information")
    if speed:
        tables["SpeedRows"] = speed_table(speed)
        tables["SlowDownRows"] = slow_down_table(speed)
        entry = speed["radii"][f"{SLOW_DOWN_RADIUS:g}"]
        for group, word in (("1 target", "Single"), ("2-5 targets", "Multi")):
            rmse = entry[group]["rmse"]
            values[f"LengthSpeedRounding{word}"] = number("target_L", rmse["both 1e-06"])
            slow = speed["radii"]["0.1"][group]["rmse"]["both 0.05"]
            values[f"LengthSlowFive{word}"] = number("target_L", slow)
        values["SpeedScenes"] = str(speed["scenes"])
    artifact = load("speed_artifact")
    if artifact:
        rmse = {row["noise"]: row["rmse"] for row in artifact["results"]}
        values["ArtefactClean"] = number("target_L", rmse[0.0])
        values["ArtefactNoiseSmall"] = number("target_L", rmse[1e-4])
        values["ArtefactNoiseMilli"] = number("target_L", rmse[1e-3])
        values["ArtefactPrior"] = number("target_L", artifact["results"][0]["prior_mean_guess"])
        values["ArtefactTestWalks"] = str(artifact["test_walks"])
    for prefix, block in comparisons.items():
        if block:
            tables[f"{prefix}ComparisonRows"] = comparison_table(block)
            tables[f"{prefix}RatioRows"] = ratio_table(block)
            if prefix:
                values |= comparison_macros(block, prefix)
    noisy_cells = load(f"cell_graph_noise{NOISE:g}")
    for prefix, block in (("", cells), ("Noise", noisy_cells)):
        if block:
            tables[f"{prefix}CellRows"] = cell_table(block)
            values |= {f"{prefix}{key}": value for key, value in cell_macros(block).items()}
    if noisy_cells and "trained_without_noise" in noisy_cells:
        transfer = noisy_cells["trained_without_noise"]
        values["NoiseKappaCellUntrained"] = number("kappa", transfer["kappa"]["rmse"])
        values["NoiseKappaCellUntrainedCover"] = f"{100 * transfer['kappa']['coverage']:.0f}"
    lines = ["% Written by make_tables.py. Do not edit."]
    for name, value in (values | tables).items():
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")
    (ROOT / "manuscript/generated.tex").write_text("\n".join(lines) + "\n")
    blocks = {
        "speed information": speed,
        "GNN comparison": report,
        "GNN with noise": comparisons["Noise"],
        "GNN with noise, without speed": comparisons["NoiseNoSpeed"],
        "cell graph": cells,
        "cell graph with noise": noisy_cells,
    }
    missing = [name for name, block in blocks.items() if not block]
    print("wrote manuscript/generated.tex" + (f"; still missing: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
