# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------- Dados ----------
data = {
    "analysis_name": [
        "faces_vs_objects",
        "faces_vs_fonts",
        "faces_vs_false_fonts",
        "objects_vs_fonts",
        "objects_vs_false_fonts",
        "fonts_vs_false_fonts",
        "faces_vs_rest",
        "objects_vs_rest",
        "fonts_vs_rest",
        "false_fonts_vs_rest",
    ],
    "type": ["1-vs-1"] * 6 + ["1-vs-All"] * 4,
    "start_ms": [63, 62, 59, 66, 70, 70, 62, 67, 70, 69],
    "end_ms": [500] * 10,
    "peak_time": [148, 151, 151, 180, 186, 221, 149, 151, 185, 196],
    "peak_auc": [0.852, 0.844, 0.849, 0.725, 0.737, 0.629, 0.837, 0.707, 0.645, 0.684],
    "mean_auc": [0.719, 0.728, 0.743, 0.661, 0.672, 0.594, 0.712, 0.638, 0.606, 0.629],
}
df = pd.DataFrame(data)

# ---------- Ordenação ----------
cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


df["sort_key"] = df["analysis_name"].apply(sort_key)
df = df.sort_values("sort_key").reset_index(drop=True)

# ---------- Cores ----------
color_all = "#3b6fb0"
color_pair = "#d1652b"

colors = df["type"].map({"1-vs-All": color_all, "1-vs-1": color_pair})
y = np.arange(len(df))

# ---------- Figura ----------
fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(13.5, 6.8),
    sharey=True,
    gridspec_kw={"width_ratios": [1.0, 1.15]},
)

# ================= Painel A =================
for i, row in df.iterrows():
    ax1.hlines(
        y=i,
        xmin=row["start_ms"],
        xmax=row["peak_time"],
        color=colors.iloc[i],
        alpha=0.35,
        linewidth=5,
        zorder=1,
    )

ax1.scatter(
    df["start_ms"],
    y,
    marker="o",
    s=45,
    color=colors,
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
)

ax1.scatter(
    df["peak_time"],
    y,
    marker="D",
    s=60,
    color=colors,
    zorder=4,
    edgecolor="white",
    linewidth=0.8,
)

for i, row in df.iterrows():
    ax1.text(
        row["start_ms"] - 5,
        i,
        f"{int(row['start_ms'])}",
        ha="right",
        va="center",
        fontsize=8,
        color="#444",
    )
    ax1.text(
        row["peak_time"] + 5,
        i,
        f"{int(row['peak_time'])}",
        ha="left",
        va="center",
        fontsize=8,
        color=colors.iloc[i],
    )

ax1.set_yticks(y)
ax1.set_yticklabels(df["analysis_name"], fontsize=10)
ax1.set_xlabel("Time (ms)", fontsize=11)
ax1.set_title("A. Decoding onset e latência do pico", fontsize=12, fontweight="bold")
ax1.set_xlim(30, 260)
ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)
ax1.invert_yaxis()

legend_A = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Decoding onset (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Decoding onset (1-vs-1)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Peak time (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Peak time (1-vs-1)",
    ),
]
ax1.legend(
    handles=legend_A,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=2,
    fontsize=9,
    frameon=False,
)

# ================= Painel B =================
for i, row in df.iterrows():
    ax2.hlines(
        y=i,
        xmin=row["mean_auc"],
        xmax=row["peak_auc"],
        color="gray",
        linestyle=":",
        alpha=0.6,
        zorder=1,
    )

ax2.scatter(
    df["mean_auc"],
    y,
    marker="o",
    s=75,
    color=colors,
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
)
ax2.scatter(
    df["peak_auc"],
    y,
    marker="^",
    s=85,
    color=colors,
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
)

for i, row in df.iterrows():
    ax2.text(
        row["mean_auc"] - 0.008,
        i,
        f"{row['mean_auc']:.3f}",
        ha="right",
        va="center",
        fontsize=8,
        color=colors.iloc[i],
    )
    ax2.text(
        row["peak_auc"] + 0.008,
        i,
        f"{row['peak_auc']:.3f}",
        ha="left",
        va="center",
        fontsize=8,
        color=colors.iloc[i],
    )

ax2.set_xlabel("AUC", fontsize=11)
ax2.set_xlim(0.55, 0.92)
ax2.set_title("B. Desempenho de descodificação", fontsize=12, fontweight="bold")
ax2.grid(True, axis="x", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)

legend_B = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_all,
        markersize=9,
        label="Mean AUC (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="^",
        color="w",
        markerfacecolor=color_all,
        markersize=9,
        label="Peak AUC (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_pair,
        markersize=9,
        label="Mean AUC (1-vs-1)",
    ),
    Line2D(
        [0],
        [0],
        marker="^",
        color="w",
        markerfacecolor=color_pair,
        markersize=9,
        label="Peak AUC (1-vs-1)",
    ),
]
ax2.legend(
    handles=legend_B,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=2,
    fontsize=9,
    frameon=False,
)

n_all = (df["type"] == "1-vs-All").sum()
for ax in (ax1, ax2):
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

plt.tight_layout()
plt.show()
# %%
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\pen\Cohort_Results3\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q2"].copy()
df["base_name"] = df["analysis_name"].str.replace(r"_duration_\d+ms", "", regex=True)
df["duration"] = df["analysis_name"].str.extract(r"_duration_(\d+)ms").astype(int)

# ---------- Ordenação ----------
cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_ordered = sorted(df["base_name"].unique(), key=sort_key)
df["base_name"] = pd.Categorical(
    df["base_name"], categories=analyses_ordered, ordered=True
)

# ---------- Colormaps por grupo ----------
cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

norm = mcolors.Normalize(vmin=df["mean_auc"].min(), vmax=df["mean_auc"].max())


def get_color(base, mean_auc):
    cmap = cmap_all if base.endswith("_vs_rest") else cmap_pair
    return cmap(norm(mean_auc))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


# ---------- Figura ----------
durations = [500, 1000, 1500]
fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 7),
    sharey=True,
    gridspec_kw={"width_ratios": [1.0, 1.15, 1.6]},  # <-- 500 pequeno, 1500 grande
)

MIN_WIDTH_ANNOT = 40  # ms

for ax, dur in zip(axes, durations):
    sub = df[df["duration"] == dur]

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["base_name"] == analysis].reset_index(drop=True)
        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = get_color(analysis, row["mean_auc"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=0.5,
            )

            if width >= MIN_WIDTH_ANNOT:
                # Todos acima da barra, sem staggering
                if width < 80:
                    x_pos = row["start_ms"] + 5
                    ha = "left"
                else:
                    x_pos = row["start_ms"] + width / 2
                    ha = "center"

                ax.text(
                    x_pos,
                    i - 0.42,
                    fmt_p(row["p_value"]),
                    ha=ha,
                    va="center",
                    fontsize=6.5,
                    color="#333",
                )

    ax.set_xlim(0, dur + 20)
    ax.set_xticks(np.linspace(0, dur, 5, dtype=int))
    ax.axvline(dur, color="black", linestyle=":", linewidth=1, alpha=0.6)

    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

# ---------- Color bars ----------
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("Mean AUC — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("Mean AUC — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.suptitle(
    "Q2 — Manutenção da informação categorial durante a apresentação",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\pen\Cohort_Results3\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q3"].copy()

# ---------- Ordenação ----------
cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_ordered = sorted(df["analysis_name"].unique(), key=sort_key)
df["analysis_name"] = pd.Categorical(
    df["analysis_name"], categories=analyses_ordered, ordered=True
)

# ---------- Colormaps por grupo ----------
cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

norm = mcolors.Normalize(vmin=df["mean_auc"].min(), vmax=df["mean_auc"].max())


def get_color(base, mean_auc):
    cmap = cmap_all if base.endswith("_vs_rest") else cmap_pair
    return cmap(norm(mean_auc))


def fmt_p(p):
    if p < 1e-3:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


# ---------- Figura ----------
fig, ax = plt.subplots(figsize=(12, 7))

ax.axvspan(-100, 0, color="#f0f0f0", zorder=0)

ax.axvline(0, color="black", linestyle="-", linewidth=1.2, alpha=0.7, zorder=1)
ax.text(
    0,
    -0.9,
    "offset",
    ha="center",
    va="bottom",
    fontsize=9,
    color="black",
    style="italic",
)

# ---------- Barras ----------
MIN_WIDTH_ANNOT = 20  # <-- alterado de 40 para 20

for i, analysis in enumerate(analyses_ordered):
    rows = df[df["analysis_name"] == analysis].reset_index(drop=True)
    for j, row in rows.iterrows():
        width = row["end_ms"] - row["start_ms"]
        color = get_color(analysis, row["mean_auc"])

        ax.barh(
            i,
            width=width,
            left=row["start_ms"],
            height=0.55,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )

        if width >= MIN_WIDTH_ANNOT:
            if width < 80:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            ax.text(
                x_pos,
                i - 0.42,
                fmt_p(row["p_value"]),
                ha=ha,
                va="center",
                fontsize=6.5,
                color="#333",
                zorder=3,
            )

# ---------- Eixos ----------
ax.set_yticks(range(len(analyses_ordered)))
ax.set_yticklabels(analyses_ordered, fontsize=9)
ax.set_xlim(-105, 520)
ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])
ax.set_xlabel("Time (ms)", fontsize=11)
ax.set_title(
    "Q3 — Persistência da informação categorial após o desaparecimento do estímulo",
    fontsize=13,
    fontweight="bold",
)
ax.grid(True, axis="x", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.invert_yaxis()

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
ax.axhline(n_all - 0.6, color="black", linewidth=0.8, alpha=0.4)

# ---------- Color bars ----------
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.015, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("Mean AUC — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.015, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("Mean AUC — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q4"].copy()
df["base_name"] = df["analysis_name"].str.replace(r"_duration_\d+ms", "", regex=True)
df["duration"] = df["analysis_name"].str.extract(r"_duration_(\d+)ms").astype(int)

cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_ordered = sorted(df["base_name"].unique(), key=sort_key)
df["base_name"] = pd.Categorical(
    df["base_name"], categories=analyses_ordered, ordered=True
)

cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

norm = mcolors.Normalize(vmin=df["mean_auc"].min(), vmax=df["mean_auc"].max())


def get_color(base, mean_auc):
    cmap = cmap_all if base.endswith("_vs_rest") else cmap_pair
    return cmap(norm(mean_auc))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


durations = [500, 1000, 1500]
fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

for ax, dur in zip(axes, durations):
    sub = df[df["duration"] == dur]

    # Faixa cinzenta pré-offset
    ax.axvspan(-100, 0, color="#f0f0f0", zorder=0)

    # Linha vertical no offset
    ax.axvline(0, color="black", linestyle="-", linewidth=1.2, alpha=0.7, zorder=1)

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["base_name"] == analysis].reset_index(drop=True)
        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = get_color(analysis, row["mean_auc"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )

            if width < 80:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            ax.text(
                x_pos,
                i - 0.42,
                fmt_p(row["p_value"]),
                ha=ha,
                va="center",
                fontsize=6,
                color="#333",
                zorder=3,
            )

    # Eixo X com -100 incluído
    ax.set_xlim(-105, 520)
    ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])
    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()


axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.7, color="black", linewidth=0.8, alpha=0.4)

cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("Mean AUC — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("Mean AUC — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.suptitle(
    "Q4 — Efeito da duração da exposição na persistência pós-offset vs chance",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_contrasts_cluster_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q4"].copy()

# ---------- NOVO: calcular mean_diff a partir das AUCs médias ----------
df["mean_diff"] = df["A_mean_auc"] - df["B_mean_auc"]

df["contrast_type"] = df["contrast"].str.extract(r"(\d+_vs_\d+)")

cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_ordered = sorted(df["comparison"].unique(), key=sort_key)
df["comparison"] = pd.Categorical(
    df["comparison"], categories=analyses_ordered, ordered=True
)

# ---------- Colormaps por grupo ----------
cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

# ---------- ALTERADO: escala baseada em |mean_diff| ----------
effect = df["mean_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, mean_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(mean_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


# ---------- Figura ----------
contrast_types = ["500_vs_1000", "500_vs_1500", "1000_vs_1500"]

fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

for ax, ctype in zip(axes, contrast_types):
    sub = df[df["contrast_type"] == ctype]

    if len(sub) > 0:
        label_a = sub["label_a"].iloc[0]
        label_b = sub["label_b"].iloc[0]
        panel_title = f"{label_a} (A) vs. {label_b} (B)"
    else:
        panel_title = ctype.replace("_", " ")

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["comparison"] == analysis].reset_index(drop=True)
        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            # ---------- ALTERADO: cor por mean_diff ----------
            color = get_color(analysis, row["mean_diff"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=0.5,
            )

            if width < 100:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            label = f"{fmt_p(row['p_value'])} | {row['direction']}"
            ax.text(
                x_pos, i - 0.42, label, ha=ha, va="center", fontsize=6, color="#333"
            )

    ax.set_xlim(-105, 520)
    ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])
    ax.axvline(0, color="black", linestyle="-", linewidth=1.0, alpha=0.5)
    ax.set_title(panel_title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.7, color="black", linewidth=0.8, alpha=0.4)

# ---------- Color bars ----------
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("|Mean diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Mean diff| — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.suptitle(
    "Q4 — Contrastes entre durações de exposição na persistência pós-offset",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\pen\Cohort_Results3\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q5"].copy()
df["base_name"] = df["analysis_name"].str.replace(
    r"_relevance_(target|relevant|irrelevant)", "", regex=True
)
df["relevance"] = df["analysis_name"].str.extract(
    r"_relevance_(target|relevant|irrelevant)"
)

cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_ordered = sorted(df["base_name"].unique(), key=sort_key)
df["base_name"] = pd.Categorical(
    df["base_name"], categories=analyses_ordered, ordered=True
)

cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

norm = mcolors.Normalize(vmin=df["mean_auc"].min(), vmax=df["mean_auc"].max())


def get_color(base, mean_auc):
    cmap = cmap_all if base.endswith("_vs_rest") else cmap_pair
    return cmap(norm(mean_auc))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


relevance_order = ["target", "relevant", "irrelevant"]
relevance_labels = {
    "target": "Target",
    "relevant": "Relevante",
    "irrelevant": "Irrelevante",
}

fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

for ax, rel in zip(axes, relevance_order):
    sub = df[df["relevance"] == rel]

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["base_name"] == analysis].reset_index(drop=True)
        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = get_color(analysis, row["mean_auc"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=0.5,
            )

            if width < 80:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            ax.text(
                x_pos,
                i - 0.42,
                fmt_p(row["p_value"]),
                ha=ha,
                va="center",
                fontsize=6,
                color="#333",
            )

    ax.set_xlim(-105, 520)
    ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])
    ax.axvline(0, color="black", linestyle="-", linewidth=1.0, alpha=0.5)
    ax.set_title(relevance_labels[rel], fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.7, color="black", linewidth=0.8, alpha=0.4)

cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("Mean AUC — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("Mean AUC — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.suptitle(
    "Q5 — Efeito da relevância da tarefa na persistência pós-offset vs chance",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_contrasts_cluster_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q5"].copy()

# ---------- NOVO: calcular mean_diff a partir das AUCs médias ----------
df["mean_diff"] = df["A_mean_auc"] - df["B_mean_auc"]

df["contrast_type"] = df["contrast"].str.extract(
    r"(target_vs_relevant|target_vs_irrelevant|relevant_vs_irrelevant)"
)

cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


comparisons_with_data = df["comparison"].unique().tolist()
analyses_ordered = sorted(comparisons_with_data, key=sort_key)

df["comparison"] = pd.Categorical(
    df["comparison"], categories=analyses_ordered, ordered=True
)

cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

# ---------- ALTERADO: escala baseada em |mean_diff| ----------
effect = df["mean_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, mean_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(mean_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


contrast_types = [
    "target_vs_relevant",
    "target_vs_irrelevant",
    "relevant_vs_irrelevant",
]

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)

BAR_HEIGHT = 0.35
ROW_SPACING = 1.6
TEXT_OFFSET = 0.35

for ax, ctype in zip(axes, contrast_types):
    sub = df[df["contrast_type"] == ctype]

    if len(sub) > 0:
        label_a = sub["label_a"].iloc[0]
        label_b = sub["label_b"].iloc[0]
        panel_title = f"{label_a} (A) vs. {label_b} (B)"
    else:
        panel_title = ctype.replace("_", " ")

    for i, analysis in enumerate(analyses_ordered):
        y = i * ROW_SPACING
        rows = sub[sub["comparison"] == analysis].reset_index(drop=True)

        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            # ---------- ALTERADO: cor por mean_diff ----------
            color = get_color(analysis, row["mean_diff"])
            ax.barh(
                y,
                width=width,
                left=row["start_ms"],
                height=BAR_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )

            if len(rows) > 1:
                offset = TEXT_OFFSET if j % 2 == 0 else -TEXT_OFFSET
            else:
                offset = -TEXT_OFFSET

            if width < 100:
                x_pos = row["start_ms"] - 10
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            label = f"{fmt_p(row['p_value'])} | {row['direction']}"
            ax.text(
                x_pos,
                y + offset,
                label,
                ha=ha,
                va="center",
                fontsize=6.5,
                color="#333",
                zorder=3,
            )

    ax.set_xlim(-105, 520)
    ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])
    ax.axvline(0, color="black", linestyle="-", linewidth=1.0, alpha=0.5)
    ax.set_title(panel_title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

y_positions = [i * ROW_SPACING for i in range(len(analyses_ordered))]
axes[0].set_yticks(y_positions)
axes[0].set_yticklabels(analyses_ordered, fontsize=10)
axes[0].set_ylim(-0.5, len(analyses_ordered) * ROW_SPACING - 0.5)
axes[0].invert_yaxis()

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
if 0 < n_all < len(analyses_ordered):
    sep_y = n_all * ROW_SPACING - ROW_SPACING / 2
    for ax in axes:
        ax.axhline(sep_y, color="black", linewidth=0.8, alpha=0.4)

# Color bars
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.28])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("|Mean diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.18, 0.012, 0.28])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Mean diff| — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.suptitle(
    "Q5 — Contrastes entre níveis de relevância na persistência pós-offset",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()

# %%

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from collections import defaultdict

# ---------- Load ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

conditions = [
    "dur500_target",
    "dur500_relevant",
    "dur500_irrelevant",
    "dur1000_target",
    "dur1000_relevant",
    "dur1000_irrelevant",
    "dur1500_target",
    "dur1500_relevant",
    "dur1500_irrelevant",
]

cluster_list = sorted(
    df[["comparison", "cluster_id"]].drop_duplicates().values.tolist()
)

base_colors = {
    "faces_vs_objects": "#d62728",
    "faces_vs_fonts": "#ff7f0e",
    "faces_vs_false_fonts": "#9467bd",
    "fonts_vs_false_fonts": "#2ca02c",
    "faces_vs_rest": "#1f77b4",
}

comp_clusters = defaultdict(list)
for comp, cid in cluster_list:
    comp_clusters[comp].append(cid)

cluster_color = {}
for comp, cids in comp_clusters.items():
    cids_sorted = sorted(cids)
    base_rgb = np.array(to_rgb(base_colors[comp]))
    n = len(cids_sorted)
    for idx, cid in enumerate(cids_sorted):
        if n == 1:
            factor = 1.0
        else:
            factor = 0.45 + 0.55 * (idx / (n - 1))
        color = (1 - factor) + factor * base_rgb
        cluster_color[(comp, cid)] = np.clip(color, 0, 1)

max_abs_diff = df["mean_diff_ab"].abs().max()

# ---------- Figure com dois eixos: matriz + legenda ----------
fig = plt.figure(figsize=(22, 15))

# Eixo da matriz — encostado à esquerda
ax = fig.add_axes([0.02, 0.05, 0.62, 0.88])
ax.set_xlim(0, 9)
ax.set_ylim(0, 9)
ax.set_aspect("equal")

# Eixo da legenda — lado direito
leg_ax = fig.add_axes([0.66, 0.05, 0.32, 0.88])
leg_ax.set_xlim(0, 1)
leg_ax.set_ylim(0, 1)
leg_ax.axis("off")

# ---------- Fundo ----------
for i in range(9):
    for j in range(9):
        ax.add_patch(
            Rectangle(
                (j, i),
                1,
                1,
                facecolor="#f8f8f8",
                edgecolor="#dddddd",
                linewidth=0.4,
                zorder=0,
            )
        )

# ---------- Preencher células ----------
SQ = 1 / 3

for x in range(9):
    for y in range(9):
        if x >= y:
            continue
        for k, (comp, cid) in enumerate(cluster_list):
            sub_i = k // 3
            sub_j = k % 3
            sq_x = x + sub_j * SQ
            sq_y = y + (2 - sub_i) * SQ

            sub = df[
                (df["comparison"] == comp)
                & (df["cluster_id"] == cid)
                & (
                    (
                        (df["condition_a"] == conditions[x])
                        & (df["condition_b"] == conditions[y])
                    )
                    | (
                        (df["condition_a"] == conditions[y])
                        & (df["condition_b"] == conditions[x])
                    )
                )
            ]

            if len(sub) == 0:
                ax.add_patch(
                    Rectangle(
                        (sq_x, sq_y),
                        SQ,
                        SQ,
                        facecolor="#e0e0e0",
                        edgecolor="#bbbbbb",
                        linewidth=0.2,
                        zorder=1,
                    )
                )
                ax.text(
                    sq_x + SQ / 2,
                    sq_y + SQ / 2,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#888",
                    zorder=2,
                )
                continue

            r = sub.iloc[0]
            if r["condition_a"] == conditions[x]:
                diff = r["mean_diff_ab"]
            else:
                diff = -r["mean_diff_ab"]
            sig = bool(r["significant_fdr"])

            intensity = abs(diff) / max_abs_diff
            base_rgb = cluster_color[(comp, cid)]
            cell_rgb = 1 - intensity + intensity * base_rgb
            cell_rgb = np.clip(cell_rgb, 0, 1)

            ax.add_patch(
                Rectangle(
                    (sq_x, sq_y),
                    SQ,
                    SQ,
                    facecolor=cell_rgb,
                    edgecolor="#777",
                    linewidth=0.25,
                    zorder=2,
                )
            )

            if diff >= 0:
                val_str = f"{diff:.3f}"[1:]
            else:
                val_str = "-" + f"{abs(diff):.3f}"[1:]

            # VALOR — aumentado para 8
            ax.text(
                sq_x + SQ / 2,
                sq_y + SQ * 0.68,
                val_str,
                ha="center",
                va="center",
                fontsize=10,
                color="#111",
                zorder=3,
            )

            # ASTERISCO — aumentado para 11
            if sig:
                ax.text(
                    sq_x + SQ / 2,
                    sq_y + SQ * 0.40,
                    "*",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="black",
                    zorder=3,
                )

# ---------- Eixos ----------
ax.set_xticks([x + 0.5 for x in range(9)])
ax.set_xticklabels(conditions, rotation=45, ha="right", fontsize=10)
ax.set_yticks([y + 0.5 for y in range(9)])
ax.set_yticklabels(conditions, fontsize=10)
ax.invert_yaxis()
ax.tick_params(length=3)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title(
    "Q6 — Post-hocs por cluster (mean diff)", fontsize=14, fontweight="bold", pad=20
)

# ---------- LEGENDA (no eixo leg_ax) ----------
# Título
leg_ax.text(0.0, 0.98, "Clusters", fontsize=13, fontweight="bold", va="top")

y_pos = 0.93
line_h = 0.035

for comp, cid in cluster_list:
    color = cluster_color[(comp, cid)]
    leg_ax.add_patch(
        Rectangle(
            (0.0, y_pos - 0.012),
            0.035,
            0.024,
            facecolor=color,
            edgecolor="black",
            linewidth=0.5,
        )
    )
    leg_ax.text(0.06, y_pos, f"{comp} — c{cid}", fontsize=10.5, va="center")
    y_pos -= line_h

# ---------- Gradiente de magnitude ----------
grad_y0 = y_pos - 0.05
grad_x0 = 0.0
grad_w = 0.45
grad_h = 0.02

n_steps = 120
for s in range(n_steps):
    intensity = s / (n_steps - 1)
    rgb = (1 - intensity, 1 - intensity, 1 - intensity)
    leg_ax.add_patch(
        Rectangle(
            (grad_x0 + s * grad_w / n_steps, grad_y0),
            grad_w / n_steps,
            grad_h,
            facecolor=rgb,
            edgecolor="none",
        )
    )
leg_ax.add_patch(
    Rectangle(
        (grad_x0, grad_y0),
        grad_w,
        grad_h,
        facecolor="none",
        edgecolor="black",
        linewidth=0.6,
    )
)

leg_ax.text(grad_x0, grad_y0 - 0.015, "0", fontsize=9, ha="center")
leg_ax.text(
    grad_x0 + grad_w / 2,
    grad_y0 - 0.015,
    f"{max_abs_diff / 2:.2f}",
    fontsize=9,
    ha="center",
)
leg_ax.text(
    grad_x0 + grad_w, grad_y0 - 0.015, f"{max_abs_diff:.2f}", fontsize=9, ha="center"
)

leg_ax.text(
    grad_x0 + grad_w / 2,
    grad_y0 + grad_h + 0.01,
    "|mean diff|",
    fontsize=11,
    ha="center",
)

# ---------- Nota do asterisco ----------
leg_ax.text(0.0, grad_y0 - 0.06, "* = p < .05", fontsize=10, style="italic")

plt.show()


# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_interaction_cluster_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q6"].copy()

# ---------- Ordenação (mesma lógica das outras figuras) ----------
cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_ordered = sorted(df["analysis_name"].unique(), key=sort_key)
df["analysis_name"] = pd.Categorical(
    df["analysis_name"], categories=analyses_ordered, ordered=True
)

# ---------- Colormap por Mean F ----------
norm_F = mcolors.Normalize(vmin=df["mean_F"].min(), vmax=df["mean_F"].max())
cmap_F = plt.cm.YlOrRd


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


# ---------- Figura ----------
fig, ax = plt.subplots(figsize=(12, 5))

for i, analysis in enumerate(analyses_ordered):
    rows = df[df["analysis_name"] == analysis].reset_index(drop=True)
    n_clusters = len(rows)

    for j, row in rows.iterrows():
        width = row["end_ms"] - row["start_ms"]
        color = cmap_F(norm_F(row["mean_F"]))

        ax.barh(
            i,
            width=width,
            left=row["start_ms"],
            height=0.5,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )

        # Staggering se >1 cluster na mesma linha
        if n_clusters > 1:
            offset = 0.38 if j % 2 == 0 else -0.38
        else:
            offset = -0.38

        ax.text(
            row["start_ms"] + width / 2,
            i + offset,
            fmt_p(row["p_value"]),
            ha="center",
            va="center",
            fontsize=7,
            color="#333",
            zorder=3,
        )

# ---------- Eixos ----------
ax.set_yticks(range(len(analyses_ordered)))
ax.set_yticklabels(analyses_ordered, fontsize=10)

# >>>>>>>>>> ALTERAÇÃO PRINCIPAL <<<<<<<<<<
ax.set_xlim(-105, 520)
ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])

# Faixa cinzenta pré-offset (opcional, para consistência com Q3/Q4/Q5)
ax.axvspan(-100, 0, color="#f0f0f0", zorder=0)

# Linha do offset
ax.axvline(0, color="black", linestyle="-", linewidth=1.2, alpha=0.7, zorder=1)

ax.set_xlabel("Time (ms)", fontsize=11)
ax.set_title(
    "Q6 — Efeito omnibus da interação duração × relevância",
    fontsize=12,
    fontweight="bold",
)
ax.grid(True, axis="x", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.invert_yaxis()

# Separador 1-vs-All / 1-vs-1
n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
if 0 < n_all < len(analyses_ordered):
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

# ---------- Colorbar ----------
cbar_ax = fig.add_axes([0.91, 0.30, 0.015, 0.40])
cb = fig.colorbar(ScalarMappable(norm=norm_F, cmap=cmap_F), cax=cbar_ax)
cb.set_label("Mean F", fontsize=9)
cb.ax.tick_params(labelsize=8)

plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()

# %%
