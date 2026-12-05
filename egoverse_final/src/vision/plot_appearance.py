"""Publication layout for frozen appearance results; no statistics recomputed."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/appearance"
data = json.loads((OUT/"analysis.json").read_text())["paired_statistics"]
methods = ["standard_heatmap", "augmented_heatmap", "cyan_quadratic", "saturation_geometry"]
names = ["Standard CNN", "Color-augmented CNN", "Cyan quadratic", "Hue-invariant geometry"]
short = ["Standard", "Augmented", "Cyan", "Geometry"]
colors = ["#4775b8", "#bd482f", "#7c5694", "#338369"]
conditions = ["neutral", "warm_dim", "hue_shift", "desaturated"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.2), gridspec_kw={"width_ratios": [1.2, 1]})
for k, method in enumerate(methods):
    ax[0].plot(range(4), [data[c][method]["mean_mm"] for c in conditions], "o-", color=colors[k], label=names[k], markersize=3, linewidth=1.2)
    r = data["transformed_macro"][method]
    lo, hi = r["scene_bootstrap_ci_mm"]
    ax[1].errorbar(r["mean_mm"], 3-k, xerr=[[r["mean_mm"]-lo], [hi-r["mean_mm"]]], fmt="o", color=colors[k], capsize=3, markersize=4, linewidth=1.2)
ax[0].set_xticks(range(4), ["Clean", "Warm/dim", "Hue +120°", "Desat."])
ax[0].set_ylabel("Mean XY error (mm; log scale)", fontsize=7.5)
ax[0].set_yscale("log")
ax[0].set_yticks([1, 10, 100, 1000])
ax[0].yaxis.set_major_formatter(ScalarFormatter())
ax[0].set_ylim(1, 4000)
ax[0].set_title("A. Same 60 views, fixed camera", fontsize=8)
ax[1].set_yticks(range(4), short[::-1])
ax[1].set_xscale("log")
ax[1].set_xticks([50, 100, 200, 500, 1000])
ax[1].xaxis.set_major_formatter(ScalarFormatter())
ax[1].set_xlim(40, 1400)
ax[1].set_ylim(-.5, 3.5)
ax[1].set_xlabel("Mean error (mm; log scale), 95% CI", fontsize=7.5)
ax[1].set_title("B. Shifted-condition average", fontsize=8)
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(.53, 1.02), columnspacing=1.)
fig.subplots_adjust(left=.085, right=.97, bottom=.24, top=.76, wspace=.48)
fig.savefig(OUT/"appearance_robustness.pdf")
fig.savefig(OUT/"appearance_robustness.png", dpi=240)
plt.close(fig)
caption = "Offline global photometric transforms of the same 60 post-shift Isaac RGB frames. A: all-scene mean Euclidean bin XY localization error; each CNN averages errors over three seeds. B: equal-weight mean across warm/dim, +120-degree hue, and 0.25-saturation conditions; 95% intervals bootstrap paired physical scenes (10,000 resamples). Both error axes are logarithmic. Camera calibration is fixed. These localization tests do not establish real lighting/material/viewpoint robustness. Calibration images display a nearly fixed robot pose despite varied pose metadata, limiting clean-to-deployment transfer; see calibration_gap_diagnostic.json. Separate physical trials execute the prespecified seed-0 hue-shift predictions."
(OUT/"figure_caption.txt").write_text(caption)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(OUT/"figure_manifest.json").write_text(json.dumps({"plot_source_sha256": sha(__file__), "analysis_sha256": sha(OUT/"analysis.json"), "plot_changes_only": True, "reason": "Logarithmic scales and compact labels display all error magnitudes without cropping titles."}, indent=2))
