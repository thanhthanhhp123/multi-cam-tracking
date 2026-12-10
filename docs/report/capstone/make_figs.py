"""Charts and cropped photos for the report. Run: python make_figs.py (needs matplotlib, pillow).
All numbers come from docs/report/defense_numbers.md and docs/worklog (sessions 24, 42, 46, 47)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

SRC = Path("../../../data/lab/report_media/2026-11-26")
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = ["#9aa0a6", "#4a7ab8", "#2e8b57", "#d98a1f"]


def save(name):
    plt.tight_layout()
    plt.savefig(f"fig/{name}.png", dpi=220)
    plt.close()


def bars(ax, groups, series, labels, colors, ylim=100, w=0.8):
    n = len(series)
    for i, (s, lab, col) in enumerate(zip(series, labels, colors)):
        xs = [g + (i - (n - 1) / 2) * w / n for g in range(len(groups))]
        b = ax.bar(xs, s, w / n, label=lab, color=col)
        for r, v in zip(b, s):
            if v == 0:
                continue
            ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:g}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, ylim)


# 1. WildTrack: HOTA when each layer is replaced by ground truth (image-box protocol, 400 frames)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
names = ["A  real pipeline", "C  GT boxes\n+ NvDCF", "LC  GT boxes, NvDCF,\nperfect linking", "B  GT boxes,\nGT local ids", "LB  GT boxes, GT ids,\nperfect linking"]
vals = [15.70, 26.14, 37.70, 39.15, 49.31]
b = ax.bar(names, vals, color=["#c0504d", "#d98a1f", "#9aa0a6", "#4a7ab8", "#2e8b57"])
for r, v in zip(b, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9)
ax.set_ylabel("HOTA (image boxes)")
ax.set_ylim(0, 58)
plt.xticks(fontsize=7.5)
save("c01_wildtrack_layers")

# 2. WildTrack error budget
fig, ax = plt.subplots(figsize=(6.4, 2.3))
parts = [("missed / weak detector", 50.7, "#c0504d"), ("NvDCF tracker", 12.3, "#d98a1f"), ("association module", 10.9, "#4a7ab8"), ("false boxes, box shift,\nembedding path", 10.4, "#9aa0a6"), ("kept (HOTA)", 15.7, "#2e8b57")]
left = 0
for lab, v, col in parts:
    ax.barh(0, v, left=left, color=col)
    ax.text(left + v / 2, 0, f"{v:g}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(left + v / 2, 0.55 + 0.45 * (parts.index((lab, v, col)) % 2), lab, ha="center", va="bottom", fontsize=7.5)
    left += v
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 1.9); ax.set_yticks([]); ax.set_xlabel("HOTA points (100 = perfect)")
ax.spines["left"].set_visible(False)
save("c02_error_budget")

# 3. LOSO ablation (selection group)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
steps = ["baseline", "+ head-plane\nfoot model", "+ soft transit\nwindow", "+ deferred\nrevision (N=50)"]
bars(ax, steps, [[69.9, 71.5, 71.8, 79.5], [0, 78.8, 79.2, 90.4], [70, 74, 76, 82]], ["HOTA", "IDF1", "handover accuracy (%)"], C[1:], ylim=100, w=0.85)
ax.text(0, 5, "IDF1 n/a", ha="center", fontsize=7, rotation=90, color="#555")
ax.legend(loc="lower right", fontsize=8, ncol=3, frameon=False, bbox_to_anchor=(1, 1.0))
ax.set_ylabel("score")
save("c03_loso_ablation")

# 4. held-out handover by pair type
fig, ax = plt.subplots(figsize=(6.4, 3.2))
bars(ax, ["overlap", "non-overlap", "return", "total"], [[32, 44, 67, 39], [42, 53, 72, 48], [54, 33, 92, 57]], ["baseline c0", "+ foot model", "+ soft window + revision"], [C[0], C[1], C[2]], ylim=105, w=0.85)
ax.set_ylabel("handover accuracy (%)"); ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.12))
save("c04_heldout_handover")

# 5. four-way comparison, HOTA / IDF1, both groups
fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
meth = ["online,\nappearance only", "offline\nclustering", "proposed\n(online)", "linking\nceiling"]
for ax, ttl, hota, idf1 in [(axs[0], "Selection group (LOSO)", [63.9, 81.2, 79.5, 82.5], [72.9, 93.6, 90.4, 95.4]), (axs[1], "Held-out group", [45.6, 70.9, 61.2, 75.2], [47.0, 79.2, 67.2, 88.3])]:
    bars(ax, meth, [hota, idf1], ["HOTA", "IDF1"], [C[1], C[3]], ylim=118, w=0.8)
    ax.set_title(ttl, fontsize=10); ax.tick_params(axis="x", labelsize=7.5)
axs[0].legend(fontsize=8, frameon=False, loc="upper left", ncol=2); axs[0].set_ylabel("score")
save("c05_baselines")

# 6. handover accuracy by type, four methods
fig, axs = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
t = ["overlap", "non-\noverlap", "return", "total"]
data = {"Selection group": [[61, 60, 51, 59], [94, 85, 87, 89], [94, 80, 58, 82], [97, 97, 87, 95]], "Held-out group": [[29, 19, 47, 30], [64, 75, 92, 70], [54, 33, 92, 57], [68, 100, 83, 75]]}
for ax, (ttl, d) in zip(axs, data.items()):
    bars(ax, t, d, ["online, appearance only", "offline clustering", "proposed", "ceiling"], [C[0], C[3], C[2], C[1]], ylim=118, w=0.9)
    ax.set_title(ttl, fontsize=10)
    for r in ax.texts: r.set_fontsize(6)
axs[0].set_ylabel("handover accuracy (%)"); axs[0].legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
save("c06_handover_methods")

# 7. HOTA per held-out session
fig, ax = plt.subplots(figsize=(6.4, 3.2))
bars(ax, ["s1_1\noverlap", "s3_1\ncrowd", "s3_2\ncrowd", "s4_1\nsame colour"], [[48.9, 44.5, 46.0, 42.8], [70.9, 75.5, 66.2, 70.9], [74.4, 54.4, 54.0, 62.2], [81.9, 78.4, 66.2, 74.1]], ["online, appearance only", "offline clustering", "proposed", "ceiling"], [C[0], C[3], C[2], C[1]], ylim=105, w=0.9)
for r in ax.texts: r.set_fontsize(6.5)
ax.set_ylabel("HOTA"); ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.12))
save("c07_heldout_sessions")

# 8. latency / accuracy trade-off of the window length
fig, ax = plt.subplots(figsize=(6.4, 3.2))
pts = {"w250": (440, 68.3), "w500 (chosen)": (679, 73.0), "w1000": (1120, 75.3)}
ax.axvline(1000, color="#c0504d", ls="--"); ax.text(1010, 68.6, "1 s limit", color="#c0504d", fontsize=8)
for k, (x, y) in pts.items():
    ax.scatter(x, y, s=60, color="#2e8b57" if "chosen" in k else "#4a7ab8", zorder=3)
    ax.annotate(k, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8.5)
ax.set_xlabel("time to first Global ID, p95 (ms, data time)"); ax.set_ylabel("HOTA on selection group")
ax.set_xlim(300, 1300); ax.set_ylim(66, 77)
save("c08_window_tradeoff")

# photos: crop black bars, JPEG (kept out of git; heads are blurred in the source files)
def crop(src, dst, box=None):
    im = Image.open(SRC / src).convert("RGB")
    if box: im = im.crop(box)
    im.save(f"media/{dst}.jpg", quality=88)
for n in ["ok_overlap", "ok_non_overlap", "ok_return", "fail_provisional", "fail_crowd", "fail_samecolor"]:
    crop(n + ".png", n, (0, 270, 1920, 810))
for n in ["real_layout", "calib_grid", "dashboard_s2_1_t30"]:
    crop(n + ".png", n)
print("done")
