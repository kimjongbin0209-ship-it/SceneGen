"""Generate the wider-motion quality, runtime and distillation figures from recorded JSON."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


CASES = ("native", "karras6", "masked6", "distilled6", "lcm6")
CASE_LABELS = {
    "native": "Native 30", "karras6": "Karras 6", "masked6": "Transferred masked 6",
    "distilled6": "30→6 distilled", "lcm6": "LCM-LoRA 6",
}
SCENE_LABELS = {
    "ghibli-tea-valley": "Tea Terraces", "anime-indigo-lane": "Indigo Lane", "meadow": "Alpine Pasture",
}
COLORS = {"native": "#41556B", "karras6": "#6D89AD", "masked6": "#D68D52", "distilled6": "#20866E",
          "lcm6": "#8448A6"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, output):
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def bars(ax, scenes, cases, value, title, label, *, precision=1):
    positions = np.arange(len(scenes))
    width = .79 / len(cases)
    for j, case in enumerate(cases):
        xy, values = [], []
        for i, row in enumerate(scenes.values()):
            if case in row["conditions"]:
                measured = value(row, case)
                if measured is not None:
                    xy.append(positions[i] + width * (j - (len(cases) - 1) / 2))
                    values.append(measured)
        objects = ax.bar(xy, values, width * .94, color=COLORS[case], label=CASE_LABELS[case])
        ax.bar_label(objects, fmt=f"%.{precision}f", padding=3, fontsize=8)
    ax.set_title(title, loc="left", fontweight="semibold")
    ax.set_ylabel(label)
    ax.set_xticks(positions, [SCENE_LABELS[k] for k in scenes])
    ax.margins(y=.18)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)


def coverage_dots(ax, scenes, cases, route, title):
    observed = []
    for i, row in enumerate(scenes.values()):
        for j, case in enumerate(cases):
            if case not in row["conditions"]:
                continue
            value = 100 * row["conditions"][case]["coverage"][route]["min_support"]
            observed.append(value)
            x = i + .22 * (j - (len(cases) - 1) / 2)
            ax.scatter(x, value, s=38, color=COLORS[case], zorder=3)
            ax.annotate(f"{value:.2f}", (x, value), xytext=(0, -12 if value > 99.85 else 7),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_ylim(max(0, min(observed) - .32), 100.06)
    ax.set_xlim(-.58, len(scenes)-.42)
    ax.set_title(title, loc="left", fontweight="semibold")
    ax.set_ylabel("Worst-frame coverage (%)")
    ax.set_xticks(range(len(scenes)), [SCENE_LABELS[k] for k in scenes])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax.grid(axis="y", alpha=.25)
    ax.axhline(100, color="#647786", alpha=.4, linewidth=.9)


def inference_figures(summary, output):
    scenes = summary["scenes"]
    available = {case for scene in scenes.values() for case in scene["conditions"]}
    cases = [case for case in CASES if case in available]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("Wider-motion coverage and generation time", fontweight="bold")
    bars(ax[0, 0], scenes, cases,
         lambda r, k: r["conditions"][k]["seconds"]["synchronized_panorama"],
         "Panorama build", "seconds")
    bars(ax[0, 1], scenes, cases,
         lambda r, k: r["conditions"][k]["seconds"]["world_generation_and_fill"],
         "Scene build and disocclusion fill", "seconds")
    for index, (route, title) in enumerate((("wide", "Wide tour"), ("forward", "Forward tour"))):
        coverage_dots(ax[1, index], scenes, cases, route, title)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", fontsize=9, ncols=len(cases))
    save(fig, output / "coverage-and-speed.png")

    fast_cases = [case for case in cases if case != "native"]
    if not fast_cases or any("views" not in scene for scene in scenes.values()):
        return
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("Fidelity to the native 30-step wider-motion scene", fontweight="bold")
    bars(ax[0, 0], scenes, fast_cases, lambda r, k: r["conditions"][k]["panorama"]["editable_psnr_db"],
         "Editable panorama RGB", "PSNR (dB)", precision=2)
    bars(ax[0, 1], scenes, fast_cases,
         lambda r, k: r["conditions"][k]["panorama"]["blend_band_gradient_mae_8bit"],
         "Anchor blend band", "RGB gradient MAE (8-bit)", precision=2)
    for index, name in enumerate(("Front", "End of forward tour")):
        bars(ax[1, index], scenes, fast_cases,
             lambda r, k: 100 * r["views"][name]["conditions"][k]["depth_absrel"],
             name, "Depth AbsRel (%)", precision=2)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", fontsize=9, ncols=len(fast_cases))
    save(fig, output / "fidelity.png")


def training_figure(report, output):
    steps = report["updates"]
    labels = [row["step"] for row in steps]
    development = {0: report["calibration"]["initial_dev"]}
    development.update({int(step): values for step, values in report["dev"].items()})
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("Wider-motion 30→6 attention LoRA training", fontweight="bold")
    for i, (field, title) in enumerate((("terminal_mse", "Masked endpoint MSE"), ("rgb_loss", "Multi-scale RGB loss"))):
        ax[0, i].plot(labels, [row[field] for row in steps], color=COLORS["karras6"], marker=".", markersize=3, label="Training batches")
        ax[0, i].plot(list(development), [row["mean_" + field] for row in development.values()], "-o",
                      color=COLORS["distilled6"], label="Development scenes")
        ax[0, i].set_title(title, loc="left", fontweight="semibold")
        ax[0, i].legend(fontsize=8)
    audit = [row for row in steps if "loss_gradients" in row]
    for key, label, color in (("terminal_norm", "Latent", COLORS["native"]),
                              ("rgb_norm", "RGB", COLORS["karras6"]),
                              ("weighted_rgb_norm", "Weighted RGB", COLORS["distilled6"])):
        ax[1, 0].plot([row["step"] for row in audit], [row["loss_gradients"][key] for row in audit],
                      "o-", label=label, color=color)
    ax[1, 0].set_title("Loss gradient norms", loc="left", fontweight="semibold")
    ax[1, 0].legend(fontsize=8)
    memory = ax[1, 1]
    timing = memory.twinx()
    memory.plot(labels, [row["vram"]["sampled_device_peak_bytes"] / 2**30 for row in steps],
                color=COLORS["native"], marker="o", markersize=4)
    memory.axhline(20_000_000_000 / 2**30, color="#8A4444", linestyle="--", linewidth=1)
    timing.plot(labels, [row["seconds"] for row in steps], color=COLORS["masked6"], marker="x", markersize=5)
    memory.set_title("Device memory and wall time per update", loc="left", fontweight="semibold")
    memory.set_ylabel("Peak VRAM (GiB)", color=COLORS["native"])
    timing.set_ylabel("Seconds", color=COLORS["masked6"])
    for panel in ax.flat:
        panel.set_xlabel("Optimizer update")
        panel.set_xlim(-.25, max(labels) + .25)
        panel.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        panel.grid(alpha=.25)
    save(fig, output / "distillation-training.png")


def lcm_training_figure(report, output):
    rows = report["updates"]
    steps = [row["step"] for row in rows]
    dev = report["development"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("Wider-motion LCM-LoRA training", fontweight="bold")
    for panel, field, title in ((ax[0, 0], "loss", "Masked LCM training loss"),
                                (ax[1, 0], "gradient_l2", "LoRA gradient norm"),
                                (ax[1, 1], "seconds", "Wall time per update (s)")):
        panel.plot(steps, [row[field] for row in rows], ".-", color=COLORS["lcm6"])
        panel.set_title(title, loc="left", fontweight="semibold")
    checkpoints = sorted(map(int, dev))
    ax[0, 1].plot(checkpoints, [dev[str(step)]["mean_terminal_mse"] for step in checkpoints],
                  "o-", color=COLORS["lcm6"])
    ax[0, 1].set_title("Development endpoint MSE vs native 30", loc="left", fontweight="semibold")
    for panel in ax.flat:
        panel.set_xlabel("Optimizer update")
        panel.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        panel.grid(alpha=.25)
    save(fig, output / "lcm-training.png")


def grouped_scene_bars(ax, scenes, series, title, ylabel, *, label_format="{:.1f}"):
    positions = np.arange(len(scenes))
    width = .72 / len(series)
    for index, (label, color, values) in enumerate(series):
        columns = ax.bar(positions + (index - (len(series) - 1) / 2) * width,
                         values, width * .9, label=label, color=color)
        ax.bar_label(columns, labels=[label_format.format(value) for value in values], padding=3, fontsize=9)
    ax.set_xticks(positions, [SCENE_LABELS[name] for name in scenes])
    ax.set_title(title, loc="left", fontweight="semibold")
    ax.set_ylabel(ylabel)
    ax.margins(y=.22)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.23)


def original_canvas_figure(timing, demo, output):
    scenes = list(SCENE_LABELS)
    by_name = {row["scene"]: row["metrics"] for row in demo["scenes"]}
    cases = (("native25", "Submitted 25", COLORS["native"]),
             ("karras12", "Karras 12", COLORS["distilled6"]),
             ("learned-crop", "Learned crop 6", COLORS["masked6"]))
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("FastGen on the original 1,792 × 768 canvas", fontweight="bold")
    for panel, title, get_time in (
        (ax[0, 0], "Anchor and shared panorama", lambda row: row["seconds"]["synchronized_panorama"]),
        (ax[0, 1], "Measured generation stages", lambda row: row["measured_stage_total_seconds"]),
    ):
        grouped_scene_bars(panel, scenes, [(label, color, [get_time(timing["scenes"][scene][case])
                                                           for scene in scenes]) for case, label, color in cases],
                           title, "Time (s)")
    grouped_scene_bars(
        ax[1, 0], scenes,
        [(label, color, [100 * by_name[scene][case]["views"]["return"]["depth_absrel"] for scene in scenes])
         for case, label, color in cases[1:]],
        "Depth at the return camera", "AbsRel vs 19-step output (%)", label_format="{:.2f}",
    )
    ax[1, 0].axhline(5, color="#343E50", linestyle="--", linewidth=1.1)
    ax[1, 0].annotate("5% benchmark", (2.43, 5), xytext=(0, 4), textcoords="offset points",
                    ha="right", fontsize=8)
    ax[1, 0].set_xlim(-.55, 2.48)
    calls = [timing["scenes"][scenes[0]][case]["panorama_unet_calls"] for case, _, _ in cases]
    bars = ax[1, 1].bar([case[1] for case in cases], calls, color=[case[2] for case in cases], width=.48)
    ax[1, 1].bar_label(bars, padding=3)
    ax[1, 1].set_title("Shared panorama computation", loc="left", fontweight="semibold")
    ax[1, 1].set_ylabel("U-Net calls per panorama")
    ax[1, 1].margins(y=.22)
    ax[1, 1].set_axisbelow(True)
    ax[1, 1].grid(axis="y", alpha=.23)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    save(fig, output / "flat-fastgen.png")


def motion_overview_figure(published, summary, output):
    scenes = list(SCENE_LABELS)
    original = [published["scenes"][scene] for scene in scenes]
    extended = [summary["scenes"][scene]["conditions"]["native"] for scene in scenes]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    fig.suptitle("Wider camera motion and shape preservation", fontweight="bold")

    for panel, axis, units in ((ax[0, 0], "yaw", "Yaw in either direction (°)"),
                               (ax[0, 1], "forward", "Forward movement (m)")):
        field = "original_yaw_deg" if axis == "yaw" else "original_forward_m"
        grouped_scene_bars(
            panel, scenes,
            [("Original", COLORS["native"], [row[field] for row in original]),
             ("Wider-motion", COLORS["distilled6"],
              [row["motion_envelope"][axis]["envelope"]["0.01"] for row in extended])],
            "Rotation envelope" if axis == "yaw" else "Forward envelope",
            units, label_format="{:.0f}",
        )
    ax[0, 1].annotate("Sweep ends at 12 m", (.98, .96), xycoords="axes fraction",
                      va="top", ha="right", fontsize=9)
    grouped_scene_bars(
        ax[1, 0], scenes,
        [("Original", COLORS["native"], [row["original_wide_min_coverage_pct"] for row in original]),
         ("Wider-motion", COLORS["distilled6"], [100 * row["coverage"]["wide"]["min_support"] for row in extended])],
        "Worst frame, 361-frame wide tour", "Supported pixels (%)",
    )
    grouped_scene_bars(
        ax[1, 1], scenes,
        [("Initial depth shift", COLORS["masked6"], [row["depth_stretch_early"] for row in original]),
         ("Shape-preserving shift", COLORS["distilled6"], [row["depth_stretch_final"] for row in original])],
        "Depth-axis stretch on the same RGB", "Upper-decile stretch (×)",
    )
    ax[1, 1].legend(loc="upper right", fontsize=8)
    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    save(fig, output / "motion-and-geometry.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--lcm-training", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flat-demo", type=Path)
    parser.add_argument("--flat-timing", type=Path)
    parser.add_argument("--motion-inputs", type=Path)
    args = parser.parse_args()
    if not any((args.summary, args.training, args.lcm_training, args.flat_timing)):
        parser.error("Supply comparison, training or original-canvas timing data.")
    if bool(args.flat_timing) != bool(args.flat_demo) or (args.motion_inputs and not args.summary):
        parser.error("Pair the original-canvas timing with its demo, and the motion inputs with a wider summary.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summary = read(args.summary)
        inference_figures(summary, args.output)
        if args.motion_inputs:
            motion_overview_figure(read(args.motion_inputs), summary, args.output)
    if args.flat_timing:
        original_canvas_figure(read(args.flat_timing), read(args.flat_demo), args.output)
    if args.training:
        training_figure(read(args.training), args.output)
    if args.lcm_training:
        lcm_training_figure(read(args.lcm_training), args.output)


if __name__ == "__main__":
    main()
