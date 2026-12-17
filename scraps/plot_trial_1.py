# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Criação do DataFrame com os teus dados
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
    "type": [
        "1-vs-1",
        "1-vs-1",
        "1-vs-1",
        "1-vs-1",
        "1-vs-1",
        "1-vs-1",
        "1-vs-All",
        "1-vs-All",
        "1-vs-All",
        "1-vs-All",
    ],
    "start_ms": [63, 62, 59, 66, 70, 70, 62, 67, 70, 69],
    "end_ms": [500, 500, 500, 500, 500, 500, 500, 500, 500, 500],
    "peak_time": [148, 151, 151, 180, 186, 221, 149, 151, 185, 196],
    "peak_auc": [0.852, 0.844, 0.849, 0.725, 0.737, 0.629, 0.837, 0.707, 0.645, 0.684],
    "mean_auc": [0.719, 0.728, 0.743, 0.661, 0.672, 0.594, 0.712, 0.638, 0.606, 0.629],
}

df = pd.DataFrame(data)


# %%
fig, ax = plt.subplots(figsize=(10, 6))

markers = {"1-vs-1": "o", "1-vs-All": "s"}

# Desenha as extensões dos clusters (Cluster Onset até End MS)
for idx, row in df.iterrows():
    ax.hlines(
        y=row["peak_auc"],
        xmin=row["start_ms"],
        xmax=row["end_ms"],
        color="gray",
        alpha=0.3,
        linewidth=1.5,
        zorder=1,
    )

# Scatter plot com cor mapeada para Mean AUC
scatter = sns.scatterplot(
    data=df,
    x="peak_time",
    y="peak_auc",
    hue="mean_auc",
    style="type",
    markers=markers,
    s=120,
    palette="viridis",
    ax=ax,
    zorder=2,
)

# Adiciona anotações com o nome da comparação
for idx, row in df.iterrows():
    ax.text(
        row["peak_time"] + 3,
        row["peak_auc"],
        row["analysis_name"],
        fontsize=8,
        va="center",
    )

ax.set_title(
    "Decoder Dynamics: Peak Performance & Cluster Windows",
    fontsize=14,
    fontweight="bold",
)
ax.set_xlabel("Time (ms)", fontsize=12)
ax.set_ylabel("Peak AUC", fontsize=12)
ax.set_ylim(0.5, 0.9)
ax.set_xlim(40, 520)
ax.grid(True, linestyle="--", alpha=0.5)

# Ajustar legenda de cores
norm = plt.Normalize(df["mean_auc"].min(), df["mean_auc"].max())
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array([])
scatter.get_legend().remove()

cbar = fig.colorbar(sm, ax=ax)
cbar.set_label("Mean AUC", rotation=270, labelpad=15)

plt.tight_layout()
plt.show()


# %%
# Ordenar comparações agrupadas por tipo
df = df.sort_values(by=["type", "peak_auc"], ascending=[True, True]).reset_index(
    drop=True
)

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12, 6), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]}
)

y_pos = range(len(df))

# --- Painel 1: Dinâmica Temporal (ms) ---
# Barra do Cluster (Start até End)
ax1.hlines(
    y=y_pos,
    xmin=df["start_ms"],
    xmax=df["end_ms"],
    color="lightgray",
    linewidth=4,
    label="Cluster Duration",
)
# Marcação do Peak Time
ax1.plot(df["peak_time"], y_pos, "D", color="#2b5c8f", markersize=7, label="Peak Time")

ax1.set_yticks(y_pos)
ax1.set_yticklabels(df["analysis_name"], fontsize=10)
ax1.set_xlabel("Time (ms)", fontsize=11)
ax1.set_title("Cluster Window & Peak Time", fontsize=12, fontweight="bold")
ax1.grid(True, axis="x", linestyle="--", alpha=0.5)
ax1.legend(loc="lower right", fontsize=9)

# --- Painel 2: Magnitude da Descodificação (AUC) ---
# Média AUC
ax2.plot(df["mean_auc"], y_pos, "o", color="#e74c3c", markersize=8, label="Mean AUC")
# Pico AUC
ax2.plot(df["peak_auc"], y_pos, "^", color="#27ae60", markersize=8, label="Peak AUC")
# Linha a ligar Média a Pico
for i in y_pos:
    ax2.hlines(
        y=i,
        xmin=df["mean_auc"][i],
        xmax=df["peak_auc"][i],
        color="gray",
        linestyle=":",
        alpha=0.7,
    )

ax2.set_xlabel("AUC", fontsize=11)
ax2.set_xlim(0.5, 0.9)
ax2.set_title("Decoding Performance (AUC)", fontsize=12, fontweight="bold")
ax2.grid(True, axis="x", linestyle="--", alpha=0.5)
ax2.legend(loc="lower right", fontsize=9)

plt.suptitle(
    "MEEG Temporal Decoding Metrics across Comparisons",
    fontsize=14,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.show()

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
# 1-vs-All em cima, depois 1-vs-1; dentro de cada bloco, peak AUC desc
df["order"] = df["type"].map({"1-vs-All": 0, "1-vs-1": 1})
df = df.sort_values(["order", "peak_auc"], ascending=[True, False]).reset_index(
    drop=True
)

# ---------- Cores ----------
color_all = "#3b6fb0"  # azul   -> 1-vs-All
color_pair = "#d1652b"  # laranja -> 1-vs-1
color_start = "#7a7a7a"  # cinza  -> onset
colors = df["type"].map({"1-vs-All": color_all, "1-vs-1": color_pair})

y = np.arange(len(df))

# ---------- Figura ----------
fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(13.5, 6.2),
    sharey=True,
    gridspec_kw={"width_ratios": [1.15, 1.0]},
)

# ================= Painel A — Dinâmica temporal =================
# Linha onset -> peak (curta, informativa)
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

# Onset
ax1.scatter(
    df["start_ms"],
    y,
    marker="o",
    s=45,
    color=color_start,
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
)

# Peak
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

# Anotação do onset (ms)
for i, row in df.iterrows():
    ax1.text(
        row["start_ms"] - 6,
        i,
        f"{int(row['start_ms'])}",
        ha="right",
        va="center",
        fontsize=8,
        color="#444",
    )

# Linha vertical no fim de todos os clusters
ax1.axvline(500, color="black", linestyle=":", linewidth=1, alpha=0.6)
ax1.text(
    500,
    -0.9,
    "todos os clusters\nterminam aos 500 ms",
    ha="right",
    va="top",
    fontsize=8,
    color="#333",
)

ax1.set_yticks(y)
ax1.set_yticklabels(df["analysis_name"], fontsize=10)
ax1.set_xlabel("Tempo (ms)", fontsize=11)
ax1.set_title("A. Onset e latência do pico", fontsize=12, fontweight="bold")
ax1.set_xlim(30, 540)
ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)

legend_elements = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_start,
        markersize=8,
        label="Onset do cluster",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Pico (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Pico (1-vs-1)",
    ),
]
ax1.legend(
    handles=legend_elements,
    loc="lower right",
    fontsize=8,
    frameon=True,
    framealpha=0.95,
)

# ================= Painel B — AUC =================
for i, row in df.iterrows():
    ax2.hlines(
        y=i,
        xmin=row["mean_auc"],
        xmax=row["peak_auc"],
        color="gray",
        linestyle=":",
        alpha=0.7,
        zorder=1,
    )

ax2.scatter(
    df["mean_auc"],
    y,
    marker="o",
    s=75,
    color="#c0392b",
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
    label="Mean AUC",
)
ax2.scatter(
    df["peak_auc"],
    y,
    marker="^",
    s=85,
    color="#27ae60",
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
    label="Peak AUC",
)

# Anotação dos valores
for i, row in df.iterrows():
    ax2.text(
        row["mean_auc"] - 0.008,
        i,
        f"{row['mean_auc']:.3f}",
        ha="right",
        va="center",
        fontsize=8,
        color="#c0392b",
    )
    ax2.text(
        row["peak_auc"] + 0.008,
        i,
        f"{row['peak_auc']:.3f}",
        ha="left",
        va="center",
        fontsize=8,
        color="#27ae60",
    )

ax2.axvline(0.5, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
ax2.text(0.5, -0.9, "chance", ha="center", va="top", fontsize=8, color="#333")

ax2.set_xlabel("AUC", fontsize=11)
ax2.set_xlim(0.55, 0.92)
ax2.set_title("B. Desempenho de descodificação", fontsize=12, fontweight="bold")
ax2.grid(True, axis="x", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)
ax2.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.95)

# Separador visual entre os blocos
n_all = (df["type"] == "1-vs-All").sum()
for ax in (ax1, ax2):
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

plt.tight_layout()
plt.show()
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
df["order"] = df["type"].map({"1-vs-All": 0, "1-vs-1": 1})
df = df.sort_values(["order", "peak_auc"], ascending=[True, False]).reset_index(
    drop=True
)

# ---------- Cores ----------
color_all = "#3b6fb0"
color_pair = "#d1652b"
color_start = "#7a7a7a"
colors = df["type"].map({"1-vs-All": color_all, "1-vs-1": color_pair})

y = np.arange(len(df))

# ---------- Figura ----------
fig, (ax1, ax2) = plt.subplots(
    1,
    2,
    figsize=(13.5, 6.2),
    sharey=True,
    gridspec_kw={"width_ratios": [1.0, 1.15]},
)

# ================= Painel A — Dinâmica temporal =================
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
    color=color_start,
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
        row["start_ms"] - 6,
        i,
        f"{int(row['start_ms'])}",
        ha="right",
        va="center",
        fontsize=8,
        color="#444",
    )

# Nota em itálico sobre a extensão do cluster
ax1.text(
    0.98,
    0.02,
    "Todos os clusters continuam até aos 500 ms",
    transform=ax1.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color="#666",
    style="italic",
)

ax1.set_yticks(y)
ax1.set_yticklabels(df["analysis_name"], fontsize=10)
ax1.set_xlabel("Tempo (ms)", fontsize=11)
ax1.set_title("A. Onset e latência do pico", fontsize=12, fontweight="bold")
ax1.set_xlim(30, 245)  # <-- truncar o eixo
ax1.set_xticks([50, 100, 150, 200])
ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)

legend_elements = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_start,
        markersize=8,
        label="Onset do cluster",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Pico (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Pico (1-vs-1)",
    ),
]
ax1.legend(
    handles=legend_elements,
    loc="lower right",
    fontsize=8,
    frameon=True,
    framealpha=0.95,
)

# ================= Painel B — AUC =================
for i, row in df.iterrows():
    ax2.hlines(
        y=i,
        xmin=row["mean_auc"],
        xmax=row["peak_auc"],
        color="gray",
        linestyle=":",
        alpha=0.7,
        zorder=1,
    )

ax2.scatter(
    df["mean_auc"],
    y,
    marker="o",
    s=75,
    color="#c0392b",
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
    label="Mean AUC",
)
ax2.scatter(
    df["peak_auc"],
    y,
    marker="^",
    s=85,
    color="#27ae60",
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
    label="Peak AUC",
)

for i, row in df.iterrows():
    ax2.text(
        row["mean_auc"] - 0.008,
        i,
        f"{row['mean_auc']:.3f}",
        ha="right",
        va="center",
        fontsize=8,
        color="#c0392b",
    )
    ax2.text(
        row["peak_auc"] + 0.008,
        i,
        f"{row['peak_auc']:.3f}",
        ha="left",
        va="center",
        fontsize=8,
        color="#27ae60",
    )

ax2.set_xlabel("AUC", fontsize=11)
ax2.set_xlim(0.55, 0.92)
ax2.set_title("B. Desempenho de descodificação", fontsize=12, fontweight="bold")
ax2.grid(True, axis="x", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)

# Legenda movida para baixo do eixo, numa linha
ax2.legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9, frameon=False
)

# Separador visual entre blocos
n_all = (df["type"] == "1-vs-All").sum()
for ax in (ax1, ax2):
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

plt.tight_layout()
plt.show()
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

# ---------- Ordenação personalizada ----------
# 1-vs-All em cima, depois 1-vs-1; dentro de cada bloco: faces, objects, fonts, false_fonts
cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    if name.endswith("_vs_rest"):
        primary = name.replace("_vs_rest", "")
    else:
        primary = name.split("_vs_")[0]
    return (group, cat_order[primary], name)


df["sort_key"] = df["analysis_name"].apply(sort_key)
df = df.sort_values("sort_key").reset_index(drop=True)

# ---------- Cores por grupo ----------
color_all = "#3b6fb0"  # azul    -> 1-vs-All
color_pair = "#d1652b"  # laranja -> 1-vs-1
color_start = "#7a7a7a"  # cinza   -> onset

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

# ================= Painel A — Dinâmica temporal =================
# Linha onset -> pico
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

# Onset
ax1.scatter(
    df["start_ms"],
    y,
    marker="o",
    s=45,
    color=color_start,
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
)

# Pico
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

# Valores de onset (à esquerda)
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

# Valores de peak time (à direita), na cor do grupo
for i, row in df.iterrows():
    ax1.text(
        row["peak_time"] + 5,
        i,
        f"{int(row['peak_time'])}",
        ha="left",
        va="center",
        fontsize=8,
        color=colors.iloc[i],
        fontweight="bold",
    )

# Nota sobre o fim dos clusters
ax1.text(
    0.98,
    0.02,
    "Todos os clusters continuam até aos 500 ms",
    transform=ax1.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color="#666",
    style="italic",
)

ax1.set_yticks(y)
ax1.set_yticklabels(df["analysis_name"], fontsize=10)
ax1.set_xlabel("Tempo (ms)", fontsize=11)
ax1.set_title("A. Onset e latência do pico", fontsize=12, fontweight="bold")
ax1.set_xlim(30, 260)
ax1.grid(True, axis="x", linestyle="--", alpha=0.4)
ax1.set_axisbelow(True)
ax1.invert_yaxis()

# Legenda do painel A — abaixo do eixo
legend_A = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_start,
        markersize=8,
        label="Onset do cluster",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Pico (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Pico (1-vs-1)",
    ),
]
ax1.legend(
    handles=legend_A,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=3,
    fontsize=9,
    frameon=False,
)

# ================= Painel B — AUC =================
# Linha a ligar mean -> peak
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

# Mean AUC (círculo semi-transparente) e Peak AUC (triângulo opaco)
ax2.scatter(
    df["mean_auc"],
    y,
    marker="o",
    s=75,
    color=colors,
    zorder=3,
    edgecolor="white",
    linewidth=0.8,
    alpha=0.55,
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

# Valores mean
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

# Valores peak (negrito)
for i, row in df.iterrows():
    ax2.text(
        row["peak_auc"] + 0.008,
        i,
        f"{row['peak_auc']:.3f}",
        ha="left",
        va="center",
        fontsize=8,
        color=colors.iloc[i],
        fontweight="bold",
    )

ax2.set_xlabel("AUC", fontsize=11)
ax2.set_xlim(0.55, 0.92)
ax2.set_title("B. Desempenho de descodificação", fontsize=12, fontweight="bold")
ax2.grid(True, axis="x", linestyle="--", alpha=0.4)
ax2.set_axisbelow(True)

# Legenda painel B — abaixo do eixo, 2 colunas
legend_B = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_all,
        markersize=9,
        alpha=0.55,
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
        alpha=0.55,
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

# Separador entre blocos
n_all = (df["type"] == "1-vs-All").sum()
for ax in (ax1, ax2):
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

plt.tight_layout()
plt.show()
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
color_all = "#3b6fb0"  # azul    -> 1-vs-All
color_pair = "#d1652b"  # laranja -> 1-vs-1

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

# ================= Painel A — Dinâmica temporal =================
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

# Onset com cor do grupo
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

# Pico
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

# Onset (à esquerda, cinza neutro)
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

# Peak time (à direita, cor do grupo, sem bold)
for i, row in df.iterrows():
    ax1.text(
        row["peak_time"] + 5,
        i,
        f"{int(row['peak_time'])}",
        ha="left",
        va="center",
        fontsize=8,
        color=colors.iloc[i],
    )

ax1.text(
    0.98,
    0.02,
    "Todos os clusters continuam até aos 500 ms",
    transform=ax1.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color="#666",
    style="italic",
)

ax1.set_yticks(y)
ax1.set_yticklabels(df["analysis_name"], fontsize=10)
ax1.set_xlabel("Tempo (ms)", fontsize=11)
ax1.set_title("A. Onset e latência do pico", fontsize=12, fontweight="bold")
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
        label="Onset (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Onset (1-vs-1)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Pico (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Pico (1-vs-1)",
    ),
]
ax1.legend(
    handles=legend_A,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=4,
    fontsize=9,
    frameon=False,
)

# ================= Painel B — AUC =================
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
    alpha=0.55,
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
        alpha=0.55,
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
        alpha=0.55,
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
ax1.set_xlabel("Tempo (ms)", fontsize=11)
ax1.set_title("A. Onset e latência do pico", fontsize=12, fontweight="bold")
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
        label="Onset (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Onset (1-vs-1)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_all,
        markersize=8,
        label="Pico (1-vs-All)",
    ),
    Line2D(
        [0],
        [0],
        marker="D",
        color="w",
        markerfacecolor=color_pair,
        markersize=8,
        label="Pico (1-vs-1)",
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
# Q2

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------- Ler CSV ----------
# Ajusta o caminho e o separador conforme o teu ficheiro
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q2"].copy()
# ---------- Extrair nome base e duração ----------
df["base_name"] = df["analysis_name"].str.replace(r"_duration_\d+ms", "", regex=True)
df["duration"] = df["analysis_name"].str.extract(r"_duration_(\d+)ms").astype(int)

# Cluster principal = p < .001 (valor mínimo da distribuição de permutações)
df["is_main"] = df["p_value"] < 1e-3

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

# ---------- Cores ----------
color_all_dark = "#1f4e79"
color_all_light = "#a8c4e0"
color_pair_dark = "#a8431e"
color_pair_light = "#f0b89c"


def cluster_color(base, is_main):
    is_all = base.endswith("_vs_rest")
    if is_all:
        return color_all_dark if is_main else color_all_light
    return color_pair_dark if is_main else color_pair_light


def fmt_p(p):
    if p < 1e-3:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


# ================================================================
# VERSÃO A — 3 painéis, um por duração
# ================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
durations = [500, 1000, 1500]

for ax, dur in zip(axes, durations):
    sub = df[df["duration"] == dur]

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["base_name"] == analysis]
        for _, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = cluster_color(analysis, row["is_main"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=0.5,
            )
            label_y = i - 0.42 if row["is_main"] else i + 0.42
            txt = f"{fmt_p(row['p_value'])} | {row['mean_auc']:.2f}"
            ax.text(
                row["start_ms"] + width / 2,
                label_y,
                txt,
                ha="center",
                va="center",
                fontsize=6.5,
                color="#333" if row["is_main"] else "#666",
            )

    ax.axvline(dur, color="black", linestyle=":", linewidth=1, alpha=0.6)
    ax.set_xlim(0, 1550)
    ax.set_xticks([0, 250, 500, 750, 1000, 1250, 1500])
    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

legend_elements = [
    Patch(facecolor=color_all_dark, label="1-vs-All (principal)"),
    Patch(facecolor=color_all_light, label="1-vs-All (secundário)"),
    Patch(facecolor=color_pair_dark, label="1-vs-1 (principal)"),
    Patch(facecolor=color_pair_light, label="1-vs-1 (secundário)"),
]
axes[2].legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=2,
    fontsize=9,
    frameon=False,
)

plt.suptitle(
    "Q2 — Manutenção da informação categorial durante a apresentação",
    fontsize=13,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.show()


# ================================================================
# VERSÃO B — 30 linhas agrupadas por análise
# ================================================================
fig, ax = plt.subplots(figsize=(12, 12))

y_pos = 0
y_ticks = []
y_labels = []

for analysis in analyses_ordered:
    for dur in durations:
        rows = df[(df["base_name"] == analysis) & (df["duration"] == dur)]
        for _, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = cluster_color(analysis, row["is_main"])
            ax.barh(
                y_pos,
                width=width,
                left=row["start_ms"],
                height=0.7,
                color=color,
                edgecolor="white",
                linewidth=0.5,
            )
            txt = f"{fmt_p(row['p_value'])} | {row['mean_auc']:.2f}"
            ax.text(
                row["start_ms"] + width + 15,
                y_pos,
                txt,
                ha="left",
                va="center",
                fontsize=6.5,
                color="#333",
            )
        y_ticks.append(y_pos)
        y_labels.append(f"{analysis} — {dur} ms")
        y_pos += 1
    ax.axhline(y_pos - 0.5, color="gray", linewidth=0.6, alpha=0.5)
    y_pos += 0.3

ax.set_yticks(y_ticks)
ax.set_yticklabels(y_labels, fontsize=8)
ax.set_xlim(0, 1750)
ax.set_xticks([0, 250, 500, 750, 1000, 1250, 1500])
ax.set_xlabel("Tempo (ms)", fontsize=11)
ax.set_title(
    "Q2 — Manutenção da informação categorial ao longo da apresentação",
    fontsize=13,
    fontweight="bold",
)
ax.grid(True, axis="x", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.invert_yaxis()

for dur in durations:
    ax.axvline(dur, color="black", linestyle=":", linewidth=1, alpha=0.5)

ax.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.05),
    ncol=4,
    fontsize=9,
    frameon=False,
)

plt.tight_layout()
plt.show()

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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

# Normalização comum a todos os valores de mean_auc
norm = mcolors.Normalize(vmin=df["mean_auc"].min(), vmax=df["mean_auc"].max())


def get_color(base, mean_auc):
    cmap = cmap_all if base.endswith("_vs_rest") else cmap_pair
    return cmap(norm(mean_auc))


def fmt_p(p):
    if p < 1e-3:
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


# ---------- Figura ----------
durations = [500, 1000, 1500]
fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

for ax, dur in zip(axes, durations):
    sub = df[df["duration"] == dur]

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["base_name"] == analysis]
        for _, row in rows.iterrows():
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
            # Anotação por baixo: só p-value
            ax.text(
                row["start_ms"] + width / 2,
                i - 0.42,
                fmt_p(row["p_value"]),
                ha="center",
                va="center",
                fontsize=6.5,
                color="#333",
            )

    # Eixo X ajustado à duração
    ax.set_xlim(0, dur + 20)
    ax.set_xticks(np.linspace(0, dur, 5, dtype=int))
    ax.axvline(dur, color="black", linestyle=":", linewidth=1, alpha=0.6)

    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

# Separador 1-vs-All / 1-vs-1
n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

# ---------- Legendas de gradiente ----------
# Uma pequena barra de gradiente para cada grupo, à direita
from matplotlib.cm import ScalarMappable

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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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
fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

MIN_WIDTH_ANNOT = 40  # ms — só anota p-values acima deste limiar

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

            # --- anotação do p-value ---
            if width >= MIN_WIDTH_ANNOT:
                # Staggering: alterna acima / abaixo
                offset = 0.42 if j % 2 == 0 else -0.42

                # Posição horizontal: centro se largo, encostado à esquerda se estreito
                if width < 80:
                    x_pos = row["start_ms"] + 5
                    ha = "left"
                else:
                    x_pos = row["start_ms"] + width / 2
                    ha = "center"

                ax.text(
                    x_pos,
                    i + offset,
                    fmt_p(row["p_value"]),
                    ha=ha,
                    va="center",
                    fontsize=6.5,
                    color="#333",
                )

    # Eixo X ajustado à duração
    ax.set_xlim(0, dur + 20)
    ax.set_xticks(np.linspace(0, dur, 5, dtype=int))
    ax.axvline(dur, color="black", linestyle=":", linewidth=1, alpha=0.6)

    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

# Separador 1-vs-All / 1-vs-1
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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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
    gridspec_kw={"width_ratios": [1.4, 1.15, 1.0]},  # <-- larguras diferentes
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
    ax.set_xlabel("Tempo (ms)", fontsize=10)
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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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
    ax.set_xlabel("Tempo (ms)", fontsize=10)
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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


# ---------- Figura ----------
durations = [500, 1000, 1500]
fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 7),
    sharey=True,
    gridspec_kw={"width_ratios": [1.0, 1.15, 1.6]},
)

MIN_WIDTH_ANNOT = 40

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
    ax.set_xlabel("Tempo (ms)", fontsize=10)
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
from matplotlib.patches import Patch

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q3"].copy()
df["duration"] = 500  # Q3 só tem uma janela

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

# Faixa cinzenta para o período pré-offset
ax.axvspan(-100, 0, color="#f0f0f0", zorder=0)

# Linha vertical no offset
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
MIN_WIDTH_ANNOT = 40

for i, analysis in enumerate(analyses_ordered):
    rows = df[df["analysis_name"] == analysis].reset_index(drop=True)
    for j, row in rows.iterrows():
        width = row["end_ms"] - row["start_ms"]
        color = get_color(analysis, row["mean_auc"])

        # Cluster puramente pré-offset? -> hachurado
        pre_only = row["end_ms"] <= 0

        ax.barh(
            i,
            width=width,
            left=row["start_ms"],
            height=0.55,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            hatch="///" if pre_only else None,
            zorder=2,
        )

        # Anotação por baixo
        if width >= MIN_WIDTH_ANNOT:
            if width < 80:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            label = f"{fmt_p(row['p_value'])} | AUC = {row['mean_auc']:.2f}"
            ax.text(
                x_pos,
                i - 0.42,
                label,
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
ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=11)
ax.set_title(
    "Q3 — Persistência da informação categorial após o desaparecimento do estímulo",
    fontsize=13,
    fontweight="bold",
)
ax.grid(True, axis="x", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.invert_yaxis()

# Separador 1-vs-All / 1-vs-1
n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

# ---------- Legendas ----------
# Color bars
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.015, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("Mean AUC — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.015, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("Mean AUC — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

# Legenda do hachurado
legend_elements = [
    Patch(
        facecolor="#cccccc",
        edgecolor="gray",
        hatch="///",
        label="Cluster puramente pré-offset (não é persistência)",
    ),
]
ax.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    fontsize=9,
    frameon=False,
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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q3"].copy()

# ---------- Remover clusters puramente pré-offset ----------
df = df[df["end_ms"] > 0].copy()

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

# Faixa cinzenta pré-offset
ax.axvspan(-100, 0, color="#f0f0f0", zorder=0)

# Linha do offset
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
MIN_WIDTH_ANNOT = 40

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
ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=11)
ax.set_title(
    "Q3 — Persistência da informação categorial após o desaparecimento do estímulo",
    fontsize=13,
    fontweight="bold",
)
ax.grid(True, axis="x", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.invert_yaxis()

# Separador 1-vs-All / 1-vs-1
n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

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

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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

# Faixa cinzenta pré-offset (referência visual)
ax.axvspan(-100, 0, color="#f0f0f0", zorder=0)

# Linha do offset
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
MIN_WIDTH_ANNOT = 40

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
ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=11)
ax.set_title(
    "Q3 — Persistência da informação categorial após o desaparecimento do estímulo",
    fontsize=13,
    fontweight="bold",
)
ax.grid(True, axis="x", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)
ax.invert_yaxis()

# Separador 1-vs-All / 1-vs-1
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

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q4"].copy()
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

# ---------- Colormaps ----------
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
durations = [500, 1000, 1500]
fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 7),
    sharey=True,
    gridspec_kw={"width_ratios": [1.0, 1.15, 1.6]},
)

MIN_WIDTH_ANNOT = 40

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

    ax.set_xlim(0, 520)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.7, color="black", linewidth=0.8, alpha=0.4)

# Color bars
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.25])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("Mean AUC — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("Mean AUC — 1-vs-1", fontsize=8)
cb_pair.ax.tick_params(labelsize=7)

plt.suptitle(
    "Q4 — Efeito da duração da exposição na persistência pós-offset",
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
        return "p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


durations = [500, 1000, 1500]
fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

MIN_WIDTH_ANNOT = 40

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

    ax.set_xlim(0, 520)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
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
    "Q4 — Efeito da duração da exposição na persistência pós-offset",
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

    ax.set_xlim(0, 520)
    ax.set_xticks([0, 100, 200, 300, 400, 500])
    ax.set_title(f"Duração = {dur} ms", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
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
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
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

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_contrasts_cluster_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q4"].copy()

# Extrair tipo de contraste (ex.: "500_vs_1000")
df["contrast_type"] = df["contrast"].str.extract(r"(\d+_vs_\d+)")

# Ordenação das análises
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

# ---------- Colormap único (magnitude do efeito) ----------
effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())
cmap_effect = mcolors.LinearSegmentedColormap.from_list(
    "effect_gradient", ["#f0f0f0", "#2c3e50"]
)


def get_color(peak_diff):
    return cmap_effect(norm(abs(peak_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


# ---------- Figura ----------
contrast_types = ["500_vs_1000", "500_vs_1500", "1000_vs_1500"]
contrast_labels = {
    "500_vs_1000": "500 vs. 1000 ms",
    "500_vs_1500": "500 vs. 1500 ms",
    "1000_vs_1500": "1000 vs. 1500 ms",
}

fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

for ax, ctype in zip(axes, contrast_types):
    sub = df[df["contrast_type"] == ctype]

    for i, analysis in enumerate(analyses_ordered):
        rows = sub[sub["comparison"] == analysis].reset_index(drop=True)
        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = get_color(row["peak_diff"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=0.5,
            )

            # Anotação: p-value + direção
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
    ax.set_title(contrast_labels[ctype], fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=9)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
for ax in axes:
    ax.axhline(n_all - 0.7, color="black", linewidth=0.8, alpha=0.4)

# Color bar
cbar_ax = fig.add_axes([0.91, 0.30, 0.012, 0.40])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_effect), cax=cbar_ax)
cb.set_label("|Peak diff| (magnitude do efeito)", fontsize=8)
cb.ax.tick_params(labelsize=7)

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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_contrasts_cluster_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q4"].copy()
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

# ---------- Colormaps por grupo (igual aos outros) ----------
cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, peak_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(peak_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


# ---------- Figura ----------
contrast_types = ["500_vs_1000", "500_vs_1500", "1000_vs_1500"]

fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

for ax, ctype in zip(axes, contrast_types):
    sub = df[df["contrast_type"] == ctype]

    # Extrair label_a e label_b para o título do painel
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
            color = get_color(analysis, row["peak_diff"])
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
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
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
cb_all.set_label("|Peak diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Peak diff| — 1-vs-1", fontsize=8)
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
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_contrasts_cluster_table.csv",
    sep=",",
)

df = df_all[df_all["question"] == "Q5"].copy()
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


analyses_ordered = sorted(df["comparison"].unique(), key=sort_key)
df["comparison"] = pd.Categorical(
    df["comparison"], categories=analyses_ordered, ordered=True
)

cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, peak_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(peak_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


contrast_types = [
    "target_vs_relevant",
    "target_vs_irrelevant",
    "relevant_vs_irrelevant",
]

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
            color = get_color(analysis, row["peak_diff"])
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
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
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
cb_all.set_label("|Peak diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Peak diff| — 1-vs-1", fontsize=8)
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


analyses_ordered = sorted(df["comparison"].unique(), key=sort_key)
df["comparison"] = pd.Categorical(
    df["comparison"], categories=analyses_ordered, ordered=True
)

cmap_all = mcolors.LinearSegmentedColormap.from_list(
    "blues_custom", ["#dbe9f6", "#08306b"]
)
cmap_pair = mcolors.LinearSegmentedColormap.from_list(
    "oranges_custom", ["#fde3cf", "#7f2704"]
)

effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, peak_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(peak_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


contrast_types = [
    "target_vs_relevant",
    "target_vs_irrelevant",
    "relevant_vs_irrelevant",
]

fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)

BAR_HEIGHT = 0.7  # <-- mais espesso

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

        # Faixa cinzenta se não houver clusters nesta linha
        if len(rows) == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f5f5f5", zorder=0)

        for j, row in rows.iterrows():
            width = row["end_ms"] - row["start_ms"]
            color = get_color(analysis, row["peak_diff"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=BAR_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )

            # --- staggering ---
            n_clusters = len(rows)
            if n_clusters > 1:
                offset = 0.50 if j % 2 == 0 else -0.50
            else:
                offset = -0.50

            if width < 100:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            label = f"{fmt_p(row['p_value'])} | {row['direction']}"
            ax.text(
                x_pos,
                i + offset,
                label,
                ha=ha,
                va="center",
                fontsize=6,
                color="#333",
                zorder=3,
            )

    ax.set_xlim(-105, 520)
    ax.set_xticks([-100, -50, 0, 100, 200, 300, 400, 500])
    ax.axvline(0, color="black", linestyle="-", linewidth=1.0, alpha=0.5)
    ax.set_title(panel_title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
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
cb_all.set_label("|Peak diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.20, 0.012, 0.25])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Peak diff| — 1-vs-1", fontsize=8)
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


# ---------- Filtrar apenas linhas com pelo menos 1 cluster ----------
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

effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, peak_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(peak_diff)))


def fmt_p(p):
    if p < 1e-3:
        return "< .001"
    return f"{p:.3f}".replace("0.", ".")


contrast_types = [
    "target_vs_relevant",
    "target_vs_irrelevant",
    "relevant_vs_irrelevant",
]

# ---------- Figura mais compacta ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), sharey=True)

BAR_HEIGHT = 0.55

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
            color = get_color(analysis, row["peak_diff"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=BAR_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )

            # Staggering se houver >1 cluster na mesma linha
            if len(rows) > 1:
                offset = 0.45 if j % 2 == 0 else -0.45
            else:
                offset = -0.42

            if width < 100:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            label = f"{fmt_p(row['p_value'])} | {row['direction']}"
            ax.text(
                x_pos,
                i + offset,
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
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=10)

# Separador 1-vs-All / 1-vs-1
n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
if 0 < n_all < len(analyses_ordered):
    for ax in axes:
        ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.28])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("|Peak diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.18, 0.012, 0.28])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Peak diff| — 1-vs-1", fontsize=8)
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

effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, peak_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(peak_diff)))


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

BAR_HEIGHT = 0.35  # <-- mais finas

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
            color = get_color(analysis, row["peak_diff"])
            ax.barh(
                i,
                width=width,
                left=row["start_ms"],
                height=BAR_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=2,
            )

            # Staggering se >1 cluster na mesma linha
            if len(rows) > 1:
                offset = 0.32 if j % 2 == 0 else -0.32
            else:
                offset = -0.32

            if width < 100:
                x_pos = row["start_ms"] + 5
                ha = "left"
            else:
                x_pos = row["start_ms"] + width / 2
                ha = "center"

            label = f"{fmt_p(row['p_value'])} | {row['direction']}"
            ax.text(
                x_pos,
                i + offset,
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
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

axes[0].set_yticks(range(len(analyses_ordered)))
axes[0].set_yticklabels(analyses_ordered, fontsize=10)

n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
if 0 < n_all < len(analyses_ordered):
    for ax in axes:
        ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.28])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("|Peak diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.18, 0.012, 0.28])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Peak diff| — 1-vs-1", fontsize=8)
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

effect = df["peak_diff"].abs()
norm = mcolors.Normalize(vmin=effect.min(), vmax=effect.max())


def get_color(analysis, peak_diff):
    cmap = cmap_all if analysis.endswith("_vs_rest") else cmap_pair
    return cmap(norm(abs(peak_diff)))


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
ROW_SPACING = 1.6  # <-- mais espaço entre linhas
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
            color = get_color(analysis, row["peak_diff"])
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
    ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=10)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

# Y-ticks e labels com o novo espaçamento
y_positions = [i * ROW_SPACING for i in range(len(analyses_ordered))]
axes[0].set_yticks(y_positions)
axes[0].set_yticklabels(analyses_ordered, fontsize=10)
axes[0].set_ylim(-0.5, len(analyses_ordered) * ROW_SPACING - 0.5)
axes[0].invert_yaxis()

# Separador 1-vs-All / 1-vs-1 (com o novo espaçamento)
n_all = sum(1 for a in analyses_ordered if a.endswith("_vs_rest"))
if 0 < n_all < len(analyses_ordered):
    sep_y = n_all * ROW_SPACING - ROW_SPACING / 2
    for ax in axes:
        ax.axhline(sep_y, color="black", linewidth=0.8, alpha=0.4)

# Color bars
cbar_ax_all = fig.add_axes([0.91, 0.55, 0.012, 0.28])
cb_all = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_all), cax=cbar_ax_all)
cb_all.set_label("|Peak diff| — 1-vs-All", fontsize=8)
cb_all.ax.tick_params(labelsize=7)

cbar_ax_pair = fig.add_axes([0.91, 0.18, 0.012, 0.28])
cb_pair = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap_pair), cax=cbar_ax_pair)
cb_pair.set_label("|Peak diff| — 1-vs-1", fontsize=8)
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
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
import seaborn as sns

# ---------- Paths ----------
OMNI_PATH = r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_interaction_cluster_table.csv"
POSTHOC_PATH = (
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv"
)

# ---------- Load ----------
df_omni = pd.read_csv(OMNI_PATH, sep=",")
df_omni = df_omni[df_omni["question"] == "Q6"].copy()

df_post = pd.read_csv(POSTHOC_PATH, sep=",")
df_post = df_post[df_post["question"] == "Q6"].copy()


# ===================== FIGURE 1: OMNIBUS =====================
cat_order = {"faces": 0, "objects": 1, "fonts": 2, "false_fonts": 3}


def sort_key(name):
    group = 0 if name.endswith("_vs_rest") else 1
    primary = (
        name.replace("_vs_rest", "")
        if name.endswith("_vs_rest")
        else name.split("_vs_")[0]
    )
    return (group, cat_order[primary], name)


analyses_omni = sorted(df_omni["analysis_name"].unique(), key=sort_key)

fig1, ax = plt.subplots(figsize=(12, 5))

norm_F = mcolors.Normalize(vmin=df_omni["mean_F"].min(), vmax=df_omni["mean_F"].max())
cmap_F = plt.cm.YlOrRd

for i, analysis in enumerate(analyses_omni):
    rows = df_omni[df_omni["analysis_name"] == analysis].reset_index(drop=True)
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
        )

        p_str = (
            "< .001"
            if row["p_value"] < 1e-3
            else f"{row['p_value']:.3f}".replace("0.", ".")
        )

        # Staggering se >1 cluster na mesma linha
        if n_clusters > 1:
            offset = 0.35 if j % 2 == 0 else -0.35
        else:
            offset = -0.35

        ax.text(
            row["start_ms"] + width / 2,
            i + offset,
            p_str,
            ha="center",
            va="center",
            fontsize=7,
        )

ax.set_yticks(range(len(analyses_omni)))
ax.set_yticklabels(analyses_omni, fontsize=10)
ax.set_xlabel("Tempo (ms)", fontsize=11)
ax.set_title(
    "Q6 — Efeito omnibus da interação duração × relevância",
    fontsize=12,
    fontweight="bold",
)
ax.set_xlim(100, 520)
ax.invert_yaxis()
ax.grid(True, axis="x", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)

# Separador 1-vs-All / 1-vs-1
n_all = sum(1 for a in analyses_omni if a.endswith("_vs_rest"))
if 0 < n_all < len(analyses_omni):
    ax.axhline(n_all - 0.5, color="black", linewidth=0.8, alpha=0.4)

# Colorbar
cbar_ax = fig1.add_axes([0.91, 0.30, 0.015, 0.40])
cb = fig1.colorbar(ScalarMappable(norm=norm_F, cmap=cmap_F), cax=cbar_ax)
cb.set_label("Mean F", fontsize=9)
cb.ax.tick_params(labelsize=8)

plt.tight_layout(rect=[0, 0, 0.90, 1])
plt.show()


# ===================== FIGURE 2: POST-HOC HEATMAP =====================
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

# Agregar por par (condition_a, condition_b) — média da diff, contagem de sig
agg = (
    df_post.groupby(["condition_a", "condition_b"])
    .agg(
        mean_diff=("mean_diff_ab", "mean"),
        n_sig=("significant_fdr", "sum"),
        n_total=("significant_fdr", "count"),
    )
    .reset_index()
)

# Construir matrizes simétricas
mat_diff = pd.DataFrame(np.nan, index=conditions, columns=conditions)
mat_n_sig = pd.DataFrame(0, index=conditions, columns=conditions)
mat_n_total = pd.DataFrame(0, index=conditions, columns=conditions)

for _, row in agg.iterrows():
    a, b = row["condition_a"], row["condition_b"]
    if a in conditions and b in conditions:
        mat_diff.loc[a, b] = row["mean_diff"]
        mat_diff.loc[b, a] = -row["mean_diff"]
        mat_n_sig.loc[a, b] = row["n_sig"]
        mat_n_sig.loc[b, a] = row["n_sig"]
        mat_n_total.loc[a, b] = row["n_total"]
        mat_n_total.loc[b, a] = row["n_total"]

# Máscara: mostrar só triângulo inferior
mask = np.triu(np.ones_like(mat_diff, dtype=bool), k=0)

# Anotações com magnitude + estrelas de significância
annot = pd.DataFrame("", index=conditions, columns=conditions)
for i, a in enumerate(conditions):
    for j, b in enumerate(conditions):
        if mask[i, j]:
            continue
        val = mat_diff.iloc[i, j]
        n_sig = mat_n_sig.iloc[i, j]
        n_tot = mat_n_total.iloc[i, j]
        if n_tot == 0:
            continue
        frac = n_sig / n_tot
        if frac == 1.0:
            stars = "***"
        elif frac >= 0.5:
            stars = "**"
        elif frac > 0:
            stars = "*"
        else:
            stars = ""
        annot.iloc[i, j] = f"{val:+.2f}{stars}"

fig2, ax = plt.subplots(figsize=(9.5, 8.5))

vmax = np.nanmax(np.abs(mat_diff.values))

sns.heatmap(
    mat_diff,
    mask=mask,
    cmap="RdBu",
    center=0,
    vmin=-vmax,
    vmax=vmax,
    annot=annot,
    fmt="",
    annot_kws={"fontsize": 7.5},
    cbar_kws={"label": "Mean diff (A − B)", "shrink": 0.6},
    ax=ax,
    square=True,
    linewidths=0.5,
    linecolor="white",
)

ax.set_title(
    "Q6 — Post-hocs agregados nos 9 clusters", fontsize=12, fontweight="bold", pad=15
)
ax.set_xlabel("")
ax.set_ylabel("")

ax.set_xticklabels(conditions, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(conditions, rotation=0, fontsize=9)

# Separadores de duração (blocos de 3)
for pos in [3, 6]:
    ax.axhline(pos, color="black", linewidth=1.5, alpha=0.6)
    ax.axvline(pos, color="black", linewidth=1.5, alpha=0.6)

plt.tight_layout()
plt.show()
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

# ---------- Ler CSV ----------
df_all = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_clusters_vs_chance_table.csv",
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
ax.set_xlabel("Tempo relativo ao offset (ms)", fontsize=11)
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------- Ler CSV ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

# ---------- Construir matriz 3×3 por comparação ----------
durations = [500, 1000, 1500]
relevances = ["target", "relevant", "irrelevant"]


def build_auc_matrix(sub):
    """Matriz 3×3 (duração × relevância) de AUC média, agregada entre clusters."""
    records = []
    for _, row in sub.iterrows():
        records.append({"condition": row["condition_a"], "auc": row["mean_auc_a"]})
        records.append({"condition": row["condition_b"], "auc": row["mean_auc_b"]})
    df_cond = pd.DataFrame(records)
    avg = df_cond.groupby("condition")["auc"].mean()

    mat = np.full((len(durations), len(relevances)), np.nan)
    for i, dur in enumerate(durations):
        for j, rel in enumerate(relevances):
            cond = f"dur{dur}_{rel}"
            if cond in avg.index:
                mat[i, j] = avg[cond]
    return mat


# ---------- Cores por relevância (estilo MATLAB) ----------
colors_rel = {
    "target": "#e41a1c",  # vermelho
    "relevant": "#4daf4a",  # verde
    "irrelevant": "#377eb8",  # azul
}

# ---------- Uma figura por comparação ----------
comparisons = sorted(df["comparison"].unique())

for comp in comparisons:
    sub = df[df["comparison"] == comp]
    mat = build_auc_matrix(sub)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Posições
    _x = np.arange(len(durations))  # eixo X = duração
    _y = np.arange(len(relevances))  # eixo Y = relevância
    _xx, _yy = np.meshgrid(_x, _y)
    x, y = _xx.ravel(), _yy.ravel()

    top = mat.ravel()
    bottom = np.zeros_like(top)
    width = 0.6
    depth = 0.6

    color_list = [colors_rel[relevances[yv]] for yv in y]

    ax.bar3d(
        x,
        y,
        bottom,
        width,
        depth,
        top,
        color=color_list,
        edgecolor="black",
        linewidth=0.8,
        shade=True,
    )

    # Eixos
    ax.set_xticks(_x + width / 2)
    ax.set_xticklabels([f"{d} ms" for d in durations], fontsize=10)
    ax.set_yticks(_y + depth / 2)
    ax.set_yticklabels(relevances, fontsize=10)
    ax.set_zlabel("Mean AUC", fontsize=11)

    # Limites do eixo Z
    zmin = np.nanmin(mat) * 0.95
    zmax = np.nanmax(mat) * 1.05
    ax.set_zlim(zmin, zmax)

    # Vista inicial
    ax.view_init(elev=25, azim=-45)

    ax.set_title(f"Q6 — {comp}", fontsize=12, fontweight="bold", pad=15)

    plt.tight_layout()
    plt.show()
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------- Ler CSV ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

durations = [500, 1000, 1500]
relevances = ["target", "relevant", "irrelevant"]


def build_auc_matrix(sub):
    records = []
    for _, row in sub.iterrows():
        records.append({"condition": row["condition_a"], "auc": row["mean_auc_a"]})
        records.append({"condition": row["condition_b"], "auc": row["mean_auc_b"]})
    df_cond = pd.DataFrame(records)
    avg = df_cond.groupby("condition")["auc"].mean()

    mat = np.full((len(durations), len(relevances)), np.nan)
    for i, dur in enumerate(durations):
        for j, rel in enumerate(relevances):
            cond = f"dur{dur}_{rel}"
            if cond in avg.index:
                mat[i, j] = avg[cond]
    return mat


colors_rel = {
    "target": "#e41a1c",
    "relevant": "#4daf4a",
    "irrelevant": "#377eb8",
}

comparisons = sorted(df["comparison"].unique())

for comp in comparisons:
    sub = df[df["comparison"] == comp]
    mat = build_auc_matrix(sub)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    _x = np.arange(len(durations))
    _y = np.arange(len(relevances))
    _xx, _yy = np.meshgrid(_x, _y)
    x, y = _xx.ravel(), _yy.ravel()

    top = mat.ravel()
    bottom = np.zeros_like(top)
    width = 0.8  # <-- maior -> barras encostadas
    depth = 0.8  # <-- idem

    color_list = [colors_rel[relevances[yv]] for yv in y]

    ax.bar3d(
        x,
        y,
        bottom,
        width,
        depth,
        top,
        color=color_list,
        edgecolor="black",
        linewidth=0.8,
        shade=True,
    )

    # Valores em cima de cada barra
    for xi, yi, zi in zip(x, y, top):
        if not np.isnan(zi):
            ax.text(
                xi + width / 2,
                yi + depth / 2,
                zi + 0.003,
                f"{zi:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#333",
            )

    # Eixos
    ax.set_xticks(_x + width / 2)
    ax.set_xticklabels([f"{d} ms" for d in durations], fontsize=10)
    ax.set_yticks(_y + depth / 2)
    ax.set_yticklabels(relevances, fontsize=10)

    # Z-label manual à ESQUERDA
    ax.set_zlabel("")
    ax.text2D(
        -0.06,
        0.5,
        "Mean AUC",
        transform=ax.transAxes,
        rotation=90,
        va="center",
        ha="center",
        fontsize=11,
    )

    # Limites
    zmin = np.nanmin(mat) - 0.02
    zmax = np.nanmax(mat) + 0.04
    ax.set_zlim(zmin, zmax)

    # Vista
    ax.view_init(elev=25, azim=-45)
    ax.set_box_aspect((1.2, 1.0, 0.8))  # proporções da "caixa"

    ax.set_title(f"Q6 — {comp}", fontsize=12, fontweight="bold", pad=20)

    plt.tight_layout()
    plt.show()
# %%
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- Ler CSV ----------
# Ajusta o caminho do ficheiro conforme necessário
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

durations = [500, 1000, 1500]
relevances = ["target", "relevant", "irrelevant"]


def build_auc_matrix(sub):
    records = []
    for _, row in sub.iterrows():
        records.append({"condition": row["condition_a"], "auc": row["mean_auc_a"]})
        records.append({"condition": row["condition_b"], "auc": row["mean_auc_b"]})
    df_cond = pd.DataFrame(records)
    avg = df_cond.groupby("condition")["auc"].mean()

    mat = np.full((len(durations), len(relevances)), np.nan)
    for i, dur in enumerate(durations):
        for j, rel in enumerate(relevances):
            cond = f"dur{dur}_{rel}"
            if cond in avg.index:
                mat[i, j] = avg[cond]
    return mat


# Definição de cores por coluna (Duration) ou por linha (Relevance)
# Na imagem de referência, cada categoria do eixo X tem uma cor distinta.
colors_duration = [
    "#e41a1c",  # Vermelho (ex: 500 ms)
    "#4daf4a",  # Verde (ex: 1000 ms)
    "#377eb8",  # Azul (ex: 1500 ms)
]

comparisons = sorted(df["comparison"].unique())

for comp in comparisons:
    sub = df[df["comparison"] == comp]
    mat = build_auc_matrix(sub)

    fig = plt.figure(figsize=(10, 8), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    # Criar grelha de posições (X: Duration, Y: Relevance)
    _x = np.arange(len(durations))
    _y = np.arange(len(relevances))
    _xx, _yy = np.meshgrid(_x, _y)

    # Nota: Transpor/Achatar no sentido correto dos eixos
    x = _xx.T.ravel()
    y = _yy.T.ravel()

    # Altura das barras (Z)
    top = mat.ravel()
    bottom = np.zeros_like(top)

    # Dimensões das barras (largura e profundidade)
    dx = 0.45
    dy = 0.45

    # Posicionar barras centradas nas marcas dos eixos
    x_pos = x - dx / 2
    y_pos = y - dy / 2

    # Atribuir cores de acordo com a posição no eixo X (Duration)
    color_list = [colors_duration[xv] for xv in x]

    # Criar as barras 3D
    bars = ax.bar3d(
        x_pos,
        y_pos,
        bottom,
        dx,
        dy,
        top,
        color=color_list,
        edgecolor="black",
        linewidth=0.8,
        shade=True,
        alpha=0.85,
    )

    # --- Estilização semelhante à imagem de referência ---

    # 1. Desenhar o plano cinzento na base (Chão Z = 0)
    x_floor = [-0.6, len(durations) - 0.4, len(durations) - 0.4, -0.6]
    y_floor = [-0.6, -0.6, len(relevances) - 0.4, len(relevances) - 0.4]
    ax.plot_trisurf(
        x_floor, y_floor, [0, 0, 0, 0], color="#7f7f7f", alpha=0.9, zorder=1
    )

    # 2. Valores numéricos/rótulos no topo de cada barra
    for xi, yi, zi in zip(x, y, top):
        if not np.isnan(zi) and zi > 0:
            ax.text(
                xi,
                yi,
                zi + (np.nanmax(top) * 0.02),
                f"{zi:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#111111",
            )

    # 3. Configurar Eixos e Rótulos
    ax.set_xticks(_x)
    ax.set_xticklabels([f"{d} ms" for d in durations], fontsize=10)
    ax.set_xlabel("Duration", fontsize=11, labelpad=10, fontweight="bold")

    ax.set_yticks(_y)
    ax.set_yticklabels(relevances, fontsize=10)
    ax.set_ylabel("Relevance", fontsize=11, labelpad=10, fontweight="bold")

    ax.set_zlabel("Diff AUC / Mean AUC", fontsize=11, labelpad=10, fontweight="bold")

    # Adjustar limites do eixo Z
    zmax = np.nanmax(top) if not np.all(np.isnan(top)) else 1.0
    ax.set_zlim(0, zmax * 1.15)

    # Limpar fundos transparentes dos painéis 3D
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    # Cor das linhas de grelha
    ax.xaxis.pane.set_edgecolor("black")
    ax.yaxis.pane.set_edgecolor("black")
    ax.zaxis.pane.set_edgecolor("black")

    # 4. Ângulo de Visão e Proporções da Caixa
    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect((1.0, 1.0, 0.8))

    ax.set_title(
        f"Q6 Pairwise Comparison — {comp}", fontsize=13, fontweight="bold", pad=15
    )

    plt.tight_layout()
    plt.show()
# %%
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- Ler CSV ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

durations = [500, 1000, 1500]
relevances = ["target", "relevant", "irrelevant"]


def build_auc_matrix(sub):
    records = []
    for _, row in sub.iterrows():
        records.append({"condition": row["condition_a"], "auc": row["mean_auc_a"]})
        records.append({"condition": row["condition_b"], "auc": row["mean_auc_b"]})
    df_cond = pd.DataFrame(records)
    avg = df_cond.groupby("condition")["auc"].mean()

    mat = np.full((len(durations), len(relevances)), np.nan)
    for i, dur in enumerate(durations):
        for j, rel in enumerate(relevances):
            cond = f"dur{dur}_{rel}"
            if cond in avg.index:
                mat[i, j] = avg[cond]
    return mat


colors_duration = [
    "#d92525",  # Vermelho
    "#388e3c",  # Verde
    "#1976d2",  # Azul
]

comparisons = sorted(df["comparison"].unique())

for comp in comparisons:
    sub = df[df["comparison"] == comp]
    mat = build_auc_matrix(sub)

    fig = plt.figure(figsize=(10, 8), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    _x = np.arange(len(durations))
    _y = np.arange(len(relevances))
    _xx, _yy = np.meshgrid(_x, _y)

    x = _xx.T.ravel()
    y = _yy.T.ravel()

    top = mat.ravel()
    bottom = np.zeros_like(top)

    dx = 0.42
    dy = 0.42

    x_pos = x - dx / 2
    y_pos = y - dy / 2

    color_list = [colors_duration[xv] for xv in x]

    # Desenhar barras 3D
    bars = ax.bar3d(
        x_pos,
        y_pos,
        bottom,
        dx,
        dy,
        top,
        color=color_list,
        edgecolor="black",
        linewidth=0.8,
        shade=True,
        alpha=0.9,
    )

    # Base cinzenta (Plano Z = 0)
    x_floor = [-0.6, len(durations) - 0.4, len(durations) - 0.4, -0.6]
    y_floor = [-0.6, -0.6, len(relevances) - 0.4, len(relevances) - 0.4]
    ax.plot_trisurf(
        x_floor, y_floor, [0, 0, 0, 0], color="#666666", alpha=0.85, zorder=1
    )

    # ----------------------------------------------------
    # MELHORIA DOS NÚMEROS NO TOPO DAS BARRAS
    # ----------------------------------------------------
    max_val = np.nanmax(top) if not np.all(np.isnan(top)) else 1.0
    offset_z = max_val * 0.04  # Margem acima do topo da barra

    for xi, yi, zi in zip(x, y, top):
        if not np.isnan(zi) and zi > 0:
            ax.text(
                xi,
                yi,
                zi + offset_z,
                f"{zi:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#000000",
                # Caixa branca semitransparente para legibilidade perfeita
                bbox=dict(
                    boxstyle="round,pad=0.15",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.75,
                ),
            )

    # ----------------------------------------------------
    # EIXOS E LEGENDA À ESQUERDA
    # ----------------------------------------------------
    ax.set_xticks(_x)
    ax.set_xticklabels([f"{d} ms" for d in durations], fontsize=10)
    ax.set_xlabel("Duration", fontsize=11, labelpad=10, fontweight="bold")

    ax.set_yticks(_y)
    ax.set_yticklabels(relevances, fontsize=10)
    ax.set_ylabel("Relevance", fontsize=11, labelpad=10, fontweight="bold")

    # Remover rótulo 3D padrão do eixo Z
    ax.set_zlabel("")

    # Colocar legenda "Diff AUC" do LADO ESQUERDO da figura
    fig.text(
        0.04,
        0.52,
        "Diff AUC",
        va="center",
        ha="center",
        rotation=90,
        fontsize=12,
        fontweight="bold",
    )

    # Ajustar limites do Z para dar espaço aos rótulos numéricos no topo
    ax.set_zlim(0, max_val * 1.18)

    # Limpar fundos dos painéis
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    ax.xaxis.pane.set_edgecolor("#cccccc")
    ax.yaxis.pane.set_edgecolor("#cccccc")
    ax.zaxis.pane.set_edgecolor("#cccccc")

    # Configuração de vista e proporção
    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect((1.0, 1.0, 0.8))

    ax.set_title(
        f"Q6 Pairwise Comparison — {comp}", fontsize=13, fontweight="bold", pad=20
    )

    plt.tight_layout()
    # Dar uma margem à esquerda para o texto "Diff AUC" não cortar
    plt.subplots_adjust(left=0.10)
    plt.show()
# %%
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- Ler CSV ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_posthoc_pairwise.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

durations = [500, 1000, 1500]
relevances = ["target", "relevant", "irrelevant"]


def build_auc_matrix(sub):
    records = []
    for _, row in sub.iterrows():
        records.append({"condition": row["condition_a"], "auc": row["mean_auc_a"]})
        records.append({"condition": row["condition_b"], "auc": row["mean_auc_b"]})
    df_cond = pd.DataFrame(records)
    avg = df_cond.groupby("condition")["auc"].mean()

    mat = np.full((len(durations), len(relevances)), np.nan)
    for i, dur in enumerate(durations):
        for j, rel in enumerate(relevances):
            cond = f"dur{dur}_{rel}"
            if cond in avg.index:
                mat[i, j] = avg[cond]
    return mat


colors_duration = [
    "#d92525",  # Vermelho
    "#388e3c",  # Verde
    "#1976d2",  # Azul
]

comparisons = sorted(df["comparison"].unique())

for comp in comparisons:
    sub = df[df["comparison"] == comp]
    mat = build_auc_matrix(sub)

    fig = plt.figure(figsize=(10, 8), dpi=100)
    ax = fig.add_subplot(111, projection="3d")

    _x = np.arange(len(durations))
    _y = np.arange(len(relevances))
    _xx, _yy = np.meshgrid(_x, _y)

    x = _xx.T.ravel()
    y = _yy.T.ravel()

    top = mat.ravel()
    bottom = np.zeros_like(top)

    dx = 0.42
    dy = 0.42

    x_pos = x - dx / 2
    y_pos = y - dy / 2

    color_list = [colors_duration[xv] for xv in x]

    # Barras 3D — alpha mais baixo para o texto atrás ser visível
    bars = ax.bar3d(
        x_pos,
        y_pos,
        bottom,
        dx,
        dy,
        top,
        color=color_list,
        edgecolor="black",
        linewidth=0.8,
        shade=True,
        alpha=0.75,
    )

    # Base cinzenta
    x_floor = [-0.6, len(durations) - 0.4, len(durations) - 0.4, -0.6]
    y_floor = [-0.6, -0.6, len(relevances) - 0.4, len(relevances) - 0.4]
    ax.plot_trisurf(
        x_floor,
        y_floor,
        [0, 0, 0, 0],
        color="#666666",
        alpha=0.85,
        zorder=1,
    )

    # ---------- Números no topo das barras ----------
    max_val = np.nanmax(top) if not np.all(np.isnan(top)) else 1.0
    offset_z = max_val * 0.10  # <-- era 0.04, subido para 0.10

    for xi, yi, zi in zip(x, y, top):
        if not np.isnan(zi) and zi > 0:
            ax.text(
                xi,
                yi,
                zi + offset_z,
                f"{zi:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#000000",
                bbox=dict(
                    boxstyle="round,pad=0.15",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.85,
                ),
            )

    # ---------- Eixos ----------
    ax.set_xticks(_x)
    ax.set_xticklabels([f"{d} ms" for d in durations], fontsize=10)
    ax.set_xlabel("Duration", fontsize=11, labelpad=10, fontweight="bold")

    ax.set_yticks(_y)
    ax.set_yticklabels(relevances, fontsize=10)
    ax.set_ylabel("Relevance", fontsize=11, labelpad=10, fontweight="bold")

    # ---------- Z-ticks à ESQUERDA ----------
    # Truque: muda a "jugglagem" dos eixos para reposicionar o z-axis
    ax.zaxis._axinfo["juggled"] = (1, 2, 0)

    # Label do eixo Z (agora aplicado ao eixo real, à esquerda)
    ax.set_zlabel("Diff AUC", fontsize=11, labelpad=10, fontweight="bold")

    # ---------- Limites e vista ----------
    ax.set_zlim(0, max_val * 1.20)

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    ax.xaxis.pane.set_edgecolor("#cccccc")
    ax.yaxis.pane.set_edgecolor("#cccccc")
    ax.zaxis.pane.set_edgecolor("#cccccc")

    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect((1.0, 1.0, 0.8))

    ax.set_title(
        f"Q6 Pairwise Comparison — {comp}",
        fontsize=13,
        fontweight="bold",
        pad=20,
    )

    plt.tight_layout()
    plt.subplots_adjust(left=0.10)
    plt.show()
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

# ---------- Conditions ----------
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

# ---------- Cluster list (comp, cid) ----------
cluster_list = sorted(
    df[["comparison", "cluster_id"]].drop_duplicates().values.tolist()
)

# ---------- Cluster colors ----------
base_colors = {
    "faces_vs_objects": "#d62728",  # vermelho
    "faces_vs_fonts": "#ff7f0e",  # laranja
    "faces_vs_false_fonts": "#9467bd",  # roxo
    "fonts_vs_false_fonts": "#2ca02c",  # verde (3 tons)
    "faces_vs_rest": "#1f77b4",  # azul (3 tons)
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

# ---------- Max |diff| para escala de intensidade ----------
max_abs_diff = df["mean_diff_ab"].abs().max()

# ---------- Figure ----------
fig, ax = plt.subplots(figsize=(18, 14))

# Fundo cinzento claro para todas as células
for i in range(9):
    for j in range(9):
        rect = Rectangle(
            (j, 8 - i),
            1,
            1,
            facecolor="#f5f5f5",
            edgecolor="#cccccc",
            linewidth=0.5,
            zorder=0,
        )
        ax.add_patch(rect)

# ---------- Fill lower triangle ----------
SLOT = 1 / 9  # altura de cada slot (um por cluster)

for i in range(9):
    for j in range(i):
        for k, (comp, cid) in enumerate(cluster_list):
            # Procurar a row para este par (em qualquer ordem)
            sub = df[
                (df["comparison"] == comp)
                & (df["cluster_id"] == cid)
                & (
                    (
                        (df["condition_a"] == conditions[i])
                        & (df["condition_b"] == conditions[j])
                    )
                    | (
                        (df["condition_a"] == conditions[j])
                        & (df["condition_b"] == conditions[i])
                    )
                )
            ]

            slot_y = 8 - i + (9 - k - 1) * SLOT

            if len(sub) == 0:
                # Sem dados
                rect = Rectangle(
                    (j, slot_y),
                    1,
                    SLOT,
                    facecolor="#e0e0e0",
                    edgecolor="#cccccc",
                    linewidth=0.2,
                    zorder=1,
                )
                ax.add_patch(rect)
                ax.text(
                    j + 0.5,
                    slot_y + SLOT / 2,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=4.5,
                    color="#888",
                    zorder=3,
                )
            else:
                r = sub.iloc[0]

                # Sinal: queremos AUC(row i) − AUC(col j)
                if r["condition_a"] == conditions[i]:
                    diff = r["mean_diff_ab"]
                else:
                    diff = -r["mean_diff_ab"]

                sig = bool(r["significant_fdr"])

                # Cor = branco + intensidade * cor_do_cluster
                intensity = abs(diff) / max_abs_diff
                base_rgb = cluster_color[(comp, cid)]
                cell_rgb = 1 - intensity + intensity * base_rgb
                cell_rgb = np.clip(cell_rgb, 0, 1)

                rect = Rectangle(
                    (j, slot_y),
                    1,
                    SLOT,
                    facecolor=cell_rgb,
                    edgecolor="#999999",
                    linewidth=0.2,
                    zorder=2,
                )
                ax.add_patch(rect)

                # Formato ".000" / "-.000"
                if diff >= 0:
                    val_str = f"{diff:.3f}"[1:]  # ".145"
                else:
                    val_str = "-" + f"{abs(diff):.3f}"[1:]  # "-.145"

                # Valor (parte de cima do slot)
                ax.text(
                    j + 0.5,
                    slot_y + SLOT * 0.65,
                    val_str,
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="#111",
                    zorder=3,
                )

                # Asterisco (parte de baixo)
                if sig:
                    ax.text(
                        j + 0.5,
                        slot_y + SLOT * 0.20,
                        "*",
                        ha="center",
                        va="center",
                        fontsize=7,
                        fontweight="bold",
                        color="black",
                        zorder=3,
                    )

# ---------- Axes ----------
ax.set_xlim(-0.05, 9.05)
ax.set_ylim(-0.05, 9.05)
ax.set_aspect("equal")

ax.set_xticks([j + 0.5 for j in range(9)])
ax.set_xticklabels(conditions, rotation=45, ha="left", fontsize=9)
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")

ax.set_yticks([8 - i + 0.5 for i in range(9)])
ax.set_yticklabels(conditions, fontsize=9)

ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title(
    "Q6 — Post-hocs por cluster (mean diff)", fontsize=14, fontweight="bold", pad=80
)

# ---------- Legend ----------
# Cluster colors
legend_ax = fig.add_axes([0.80, 0.55, 0.18, 0.35])
legend_ax.set_xlim(0, 1)
legend_ax.set_ylim(0, 1)
legend_ax.axis("off")

legend_ax.text(0.0, 1.0, "Clusters", fontsize=11, fontweight="bold", va="top")

y_pos = 0.92
for comp, cid in cluster_list:
    color = cluster_color[(comp, cid)]
    rect = Rectangle(
        (0.0, y_pos - 0.03),
        0.10,
        0.05,
        facecolor=color,
        edgecolor="black",
        linewidth=0.5,
    )
    legend_ax.add_patch(rect)
    legend_ax.text(0.15, y_pos - 0.005, f"{comp} — c{cid}", fontsize=8, va="center")
    y_pos -= 0.095

# Magnitude gradient
grad_ax = fig.add_axes([0.80, 0.20, 0.15, 0.03])
gradient = np.linspace(0, 1, 256).reshape(1, -1)
grad_ax.imshow(gradient, aspect="auto", cmap="Greys", extent=[0, max_abs_diff, 0, 1])
grad_ax.set_yticks([])
grad_ax.set_xticks([0, max_abs_diff / 2, max_abs_diff])
grad_ax.set_xticklabels(
    ["0", f"{max_abs_diff / 2:.2f}", f"{max_abs_diff:.2f}"], fontsize=8
)
grad_ax.set_xlabel("|mean diff|", fontsize=9)
grad_ax.xaxis.set_label_position("top")
grad_ax.set_title("Magnitude", fontsize=11, fontweight="bold", pad=8)

# Nota sobre o asterisco
fig.text(0.80, 0.13, "* = significativo (FDR < .05)", fontsize=9, style="italic")

plt.tight_layout(rect=[0, 0, 0.78, 1])
plt.show()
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

# ---------- Conditions (ordem pedida: do origin para fora) ----------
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

# ---------- Cluster list ----------
cluster_list = sorted(
    df[["comparison", "cluster_id"]].drop_duplicates().values.tolist()
)

# ---------- Cluster colors ----------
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

# ---------- Max |diff| para escala ----------
max_abs_diff = df["mean_diff_ab"].abs().max()

# ---------- Figure ----------
fig, ax = plt.subplots(figsize=(20, 20))

# Fundo cinzento claro para todas as células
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

# ---------- Fill cells (x > y → abaixo da diagonal) ----------
SQ = 1 / 3  # tamanho de cada sub-quadrado

for x in range(9):
    for y in range(9):
        if x <= y:
            continue
        for k, (comp, cid) in enumerate(cluster_list):
            # posição 3×3 dentro da célula (k=0 topo-esquerda, k=8 base-direita)
            sub_i = k // 3  # 0, 1, 2 (linha)
            sub_j = k % 3  # 0, 1, 2 (coluna)
            sq_x = x + sub_j * SQ
            sq_y = y + (2 - sub_i) * SQ  # topo primeiro

            # procurar valor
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
                    fontsize=3.5,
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

            # cor = branco → cor do cluster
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

            # valor: .XXX ou -.XXX
            if diff >= 0:
                val_str = f"{diff:.3f}"[1:]
            else:
                val_str = "-" + f"{abs(diff):.3f}"[1:]

            ax.text(
                sq_x + SQ / 2,
                sq_y + SQ * 0.68,
                val_str,
                ha="center",
                va="center",
                fontsize=4,
                color="#111",
                zorder=3,
            )

            if sig:
                ax.text(
                    sq_x + SQ / 2,
                    sq_y + SQ * 0.20,
                    "*",
                    ha="center",
                    va="center",
                    fontsize=6,
                    fontweight="bold",
                    color="black",
                    zorder=3,
                )

# ---------- Axes ----------
ax.set_xlim(0, 9)
ax.set_ylim(0, 9)
ax.set_aspect("equal")

ax.set_xticks([x + 0.5 for x in range(9)])
ax.set_xticklabels(conditions, rotation=45, ha="right", fontsize=9)
ax.set_yticks([y + 0.5 for y in range(9)])
ax.set_yticklabels(conditions, fontsize=9)

ax.tick_params(length=3)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title(
    "Q6 — Post-hocs por cluster (mean diff)", fontsize=14, fontweight="bold", pad=20
)

# ---------- Legend (região vazia, topo-esquerda) ----------
# Cluster colors
legend_x0 = 0.15
legend_y_top = 8.85
line_h = 0.32

ax.text(
    legend_x0,
    legend_y_top + 0.1,
    "Clusters",
    fontsize=11,
    fontweight="bold",
    va="bottom",
)

for k, (comp, cid) in enumerate(cluster_list):
    y_pos = legend_y_top - k * line_h
    color = cluster_color[(comp, cid)]
    ax.add_patch(
        Rectangle(
            (legend_x0, y_pos - 0.12),
            0.22,
            0.22,
            facecolor=color,
            edgecolor="black",
            linewidth=0.5,
        )
    )
    ax.text(legend_x0 + 0.35, y_pos, f"{comp} — c{cid}", fontsize=8.5, va="center")

# ---------- Magnitude gradient ----------
grad_y0 = legend_y_top - len(cluster_list) * line_h - 0.6
grad_x0 = legend_x0
grad_w = 3.0
grad_h = 0.25

n_steps = 120
for s in range(n_steps):
    intensity = s / (n_steps - 1)
    rgb = (1 - intensity, 1 - intensity, 1 - intensity)
    ax.add_patch(
        Rectangle(
            (grad_x0 + s * grad_w / n_steps, grad_y0),
            grad_w / n_steps,
            grad_h,
            facecolor=rgb,
            edgecolor="none",
        )
    )
ax.add_patch(
    Rectangle(
        (grad_x0, grad_y0),
        grad_w,
        grad_h,
        facecolor="none",
        edgecolor="black",
        linewidth=0.6,
    )
)

ax.text(grad_x0, grad_y0 - 0.25, "0", fontsize=8, ha="center")
ax.text(
    grad_x0 + grad_w / 2,
    grad_y0 - 0.25,
    f"{max_abs_diff / 2:.2f}",
    fontsize=8,
    ha="center",
)
ax.text(
    grad_x0 + grad_w, grad_y0 - 0.25, f"{max_abs_diff:.2f}", fontsize=8, ha="center"
)

ax.text(
    grad_x0 + grad_w / 2,
    grad_y0 + grad_h + 0.15,
    "|mean diff|",
    fontsize=9,
    ha="center",
)

# ---------- Nota do asterisco ----------
ax.text(
    grad_x0,
    grad_y0 - 0.7,
    "* = significativo (FDR < .05)",
    fontsize=8.5,
    style="italic",
)

plt.tight_layout()
plt.show()
# %%import pandas as pd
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

# ---------- Conditions ----------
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

# ---------- Cluster list ----------
cluster_list = sorted(
    df[["comparison", "cluster_id"]].drop_duplicates().values.tolist()
)

# ---------- Cluster colors ----------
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

# ---------- Max |diff| ----------
max_abs_diff = df["mean_diff_ab"].abs().max()

# ---------- Figure ----------
fig, ax = plt.subplots(figsize=(24, 20))

# Fundo de todas as células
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

# ---------- Fill cells ----------
SQ = 1 / 3

for x in range(9):
    for y in range(9):
        if x <= y:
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
                    fontsize=5.5,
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

            ax.text(
                sq_x + SQ / 2,
                sq_y + SQ * 0.68,
                val_str,
                ha="center",
                va="center",
                fontsize=6,
                color="#111",
                zorder=3,
            )

            if sig:
                ax.text(
                    sq_x + SQ / 2,
                    sq_y + SQ * 0.20,
                    "*",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="black",
                    zorder=3,
                )

# ---------- Axes ----------
ax.set_xlim(0, 9)
ax.set_ylim(0, 9)
ax.set_aspect("equal")

ax.set_xticks([x + 0.5 for x in range(9)])
ax.set_xticklabels(conditions, rotation=45, ha="right", fontsize=10)
ax.set_yticks([y + 0.5 for y in range(9)])
ax.set_yticklabels(conditions, fontsize=10)

ax.tick_params(length=3)
for spine in ax.spines.values():
    spine.set_visible(False)

ax.set_title(
    "Q6 — Post-hocs por cluster (mean diff)", fontsize=14, fontweight="bold", pad=20
)

# ---------- Legend (lado direito, x > 9) ----------
legend_x0 = 9.5  # começa logo após o plot
legend_y_top = 8.85
line_h = 0.32

ax.text(
    legend_x0,
    legend_y_top + 0.15,
    "Clusters",
    fontsize=12,
    fontweight="bold",
    va="bottom",
)

for k, (comp, cid) in enumerate(cluster_list):
    y_pos = legend_y_top - k * line_h
    color = cluster_color[(comp, cid)]
    ax.add_patch(
        Rectangle(
            (legend_x0, y_pos - 0.12),
            0.22,
            0.22,
            facecolor=color,
            edgecolor="black",
            linewidth=0.5,
        )
    )
    ax.text(legend_x0 + 0.35, y_pos, f"{comp} — c{cid}", fontsize=9, va="center")

# ---------- Magnitude gradient (lado direito) ----------
grad_y0 = legend_y_top - len(cluster_list) * line_h - 0.6
grad_x0 = legend_x0
grad_w = 2.5
grad_h = 0.28

n_steps = 120
for s in range(n_steps):
    intensity = s / (n_steps - 1)
    rgb = (1 - intensity, 1 - intensity, 1 - intensity)
    ax.add_patch(
        Rectangle(
            (grad_x0 + s * grad_w / n_steps, grad_y0),
            grad_w / n_steps,
            grad_h,
            facecolor=rgb,
            edgecolor="none",
        )
    )
ax.add_patch(
    Rectangle(
        (grad_x0, grad_y0),
        grad_w,
        grad_h,
        facecolor="none",
        edgecolor="black",
        linewidth=0.6,
    )
)

ax.text(grad_x0, grad_y0 - 0.25, "0", fontsize=9, ha="center")
ax.text(
    grad_x0 + grad_w / 2,
    grad_y0 - 0.25,
    f"{max_abs_diff / 2:.2f}",
    fontsize=9,
    ha="center",
)
ax.text(
    grad_x0 + grad_w, grad_y0 - 0.25, f"{max_abs_diff:.2f}", fontsize=9, ha="center"
)

ax.text(
    grad_x0 + grad_w / 2,
    grad_y0 + grad_h + 0.15,
    "|mean diff|",
    fontsize=10,
    ha="center",
)

# ---------- Nota do asterisco ----------
ax.text(
    grad_x0, grad_y0 - 0.7, "* = significativo (FDR < .05)", fontsize=9, style="italic"
)

# ---------- Extender xlim para acomodar a legenda à direita ----------
ax.set_xlim(0, 13)

plt.tight_layout()
plt.show()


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
leg_ax.text(
    0.0, grad_y0 - 0.06, "* = significativo (FDR < .05)", fontsize=10, style="italic"
)

plt.show()
# %%
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

# ---------- Load ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_mean_auc_per_subject.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

# ---------- Configuração ----------
DURATIONS = [500, 1000, 1500]
RELEVANCES = ["target", "relevant", "irrelevant"]

REL_LABELS = ["Alvo", "Relevante", "Irrelevante", "Marginal\n(por duração)"]
DUR_LABELS = [f"{d} ms" for d in DURATIONS] + ["Marginal\n(por relevância)"]

CMAP = cm.get_cmap("RdYlGn")

# ---------- Clusters únicos ----------
clusters = (
    df[["comparison", "cluster_id", "start_ms", "end_ms", "cluster_p_value"]]
    .drop_duplicates()
    .sort_values(["comparison", "cluster_id"])
    .reset_index(drop=True)
)

n_clusters = len(clusters)


# ---------- Função: constrói matriz 4x4 ----------
def build_matrix(sub):
    means = sub.pivot_table(
        index="duration",
        columns="relevance",
        values="mean_auc",
        aggfunc="mean",
    ).reindex(index=DURATIONS, columns=RELEVANCES)
    M = means.values  # 3x3

    row_marg = np.nanmean(M, axis=1)
    col_marg = np.nanmean(M, axis=0)
    grand = np.nanmean(M)

    full = np.full((4, 4), np.nan)
    full[:3, :3] = M
    full[:3, 3] = row_marg
    full[3, :3] = col_marg
    full[3, 3] = grand
    return full


# ---------- Figura ----------
# Ajusta a altura conforme o número de clusters
fig, axes = plt.subplots(
    n_clusters,
    1,
    figsize=(8.5, 3.6 * n_clusters),
    constrained_layout=False,
)
if n_clusters == 1:
    axes = [axes]

for ax, (_, cinfo) in zip(axes, clusters.iterrows()):
    sub = df[
        (df["comparison"] == cinfo["comparison"])
        & (df["cluster_id"] == cinfo["cluster_id"])
    ]
    full = build_matrix(sub)

    ax.axis("off")

    # Texto das células
    cell_text = [
        [f"{full[i, j]:.3f}" if not np.isnan(full[i, j]) else "" for j in range(4)]
        for i in range(4)
    ]

    # Normalização apenas com as células centrais
    central = full[:3, :3].ravel()
    norm = Normalize(vmin=np.nanmin(central), vmax=np.nanmax(central))

    table = ax.table(
        cellText=cell_text,
        rowLabels=DUR_LABELS,
        colLabels=REL_LABELS,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1.15, 1.55)

    # Células centrais — coloridas
    for i in range(3):
        for j in range(3):
            v = full[i, j]
            table[(i + 1, j)].set_facecolor(CMAP(norm(v)))

    # Marginais (por duração — coluna direita)
    for i in range(3):
        c = table[(i + 1, 3)]
        c.set_facecolor("#f0f0f0")
        c.set_text_props(weight="bold", style="italic")

    # Marginais (por relevância — linha de baixo)
    for j in range(3):
        c = table[(4, j)]
        c.set_facecolor("#f0f0f0")
        c.set_text_props(weight="bold", style="italic")

    # Média global
    c = table[(4, 3)]
    c.set_facecolor("#e0e0e0")
    c.set_text_props(weight="bold", style="italic")

    # Cabeçalhos a negrito
    for j in range(4):
        table[(0, j)].set_text_props(weight="bold")
    for i in range(5):
        table[(i, -1)].set_text_props(weight="bold")

    # Título
    title = (
        f"{cinfo['comparison']}  |  cluster {cinfo['cluster_id']}  "
        f"({cinfo['start_ms']:.0f}–{cinfo['end_ms']:.0f} ms)  |  "
        f"p = {cinfo['cluster_p_value']:.4f}"
    )
    ax.set_title(title, fontsize=11.5, pad=14)

fig.suptitle(
    "Q6 — Interação Duração × Relevância por cluster (média de AUC)",
    fontsize=14,
    fontweight="bold",
    y=1.001,
)

fig.tight_layout()
plt.show()

# %%

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm

# ---------- Load ----------
df = pd.read_csv(
    r"C:\Users\tomas\Desktop\Cohort_Results\Group_Tables\ALL_Q6_mean_auc_per_subject.csv",
    sep=",",
)
df = df[df["question"] == "Q6"].copy()

# ---------- Configuração ----------
DURATIONS = [500, 1000, 1500]
RELEVANCES = ["target", "relevant", "irrelevant"]

REL_LABELS = ["Alvo", "Relevante", "Irrelevante", "Marginal\n(por duração)"]
DUR_LABELS = [f"{d} ms" for d in DURATIONS] + ["Marginal\n(por relevância)"]

CMAP = cm.get_cmap("RdYlGn")

# ---------- Clusters únicos ----------
clusters = (
    df[["comparison", "cluster_id", "start_ms", "end_ms", "cluster_p_value"]]
    .drop_duplicates()
    .sort_values(["comparison", "cluster_id"])
    .reset_index(drop=True)
)


# ---------- Função: constrói matriz 4x4 ----------
def build_matrix(sub):
    means = sub.pivot_table(
        index="duration",
        columns="relevance",
        values="mean_auc",
        aggfunc="mean",
    ).reindex(index=DURATIONS, columns=RELEVANCES)
    M = means.values  # 3x3

    full = np.full((4, 4), np.nan)
    full[:3, :3] = M
    full[:3, 3] = np.nanmean(M, axis=1)  # margem por duração
    full[3, :3] = np.nanmean(M, axis=0)  # margem por relevância
    full[3, 3] = np.nanmean(M)  # média global
    return full


# ---------- Função: desenha UMA tabela ----------
def plot_table(full, cinfo):
    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    ax.axis("off")

    cell_text = [
        [f"{full[i, j]:.3f}" if not np.isnan(full[i, j]) else "" for j in range(4)]
        for i in range(4)
    ]

    central = full[:3, :3].ravel()
    norm = Normalize(vmin=np.nanmin(central), vmax=np.nanmax(central))

    table = ax.table(
        cellText=cell_text,
        rowLabels=DUR_LABELS,
        colLabels=REL_LABELS,
        cellLoc="center",
        loc="center",
        bbox=[0.12, 0.05, 0.80, 0.85],  # [x0, y0, width, height] em coordenadas do eixo
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    # Células centrais — coloridas
    for i in range(3):
        for j in range(3):
            table[(i + 1, j)].set_facecolor(CMAP(norm(full[i, j])))

    # Margens — cinza
    for i in range(3):
        c = table[(i + 1, 3)]
        c.set_facecolor("#f0f0f0")
        c.set_text_props(weight="bold", style="italic")
    for j in range(3):
        c = table[(4, j)]
        c.set_facecolor("#f0f0f0")
        c.set_text_props(weight="bold", style="italic")
    c = table[(4, 3)]
    c.set_facecolor("#e0e0e0")
    c.set_text_props(weight="bold", style="italic")

    # Cabeçalhos a negrito
    for j in range(4):
        table[(0, j)].set_text_props(weight="bold")
    for i in range(1, 5):
        table[(i, -1)].set_text_props(weight="bold")

    title = (
        f"{cinfo['comparison']}  |  cluster {cinfo['cluster_id']}  "
        f"({cinfo['start_ms']:.0f}–{cinfo['end_ms']:.0f} ms)  |  "
        f"p = {cinfo['cluster_p_value']:.4f}"
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=14)

    plt.tight_layout()
    plt.show()


# ---------- Loop: mostra uma tabela de cada vez ----------
for _, cinfo in clusters.iterrows():
    sub = df[
        (df["comparison"] == cinfo["comparison"])
        & (df["cluster_id"] == cinfo["cluster_id"])
    ]
    full = build_matrix(sub)
    plot_table(full, cinfo)

n_clusters = len(clusters)
fig, axes = plt.subplots(n_clusters, 1, figsize=(8.5, 2.8 * n_clusters))

for ax, (_, cinfo) in zip(axes, clusters.iterrows()):
    sub = df[
        (df["comparison"] == cinfo["comparison"])
        & (df["cluster_id"] == cinfo["cluster_id"])
    ]
    full = build_matrix(sub)

    ax.axis("off")
    cell_text = [
        [f"{full[i, j]:.3f}" if not np.isnan(full[i, j]) else "" for j in range(4)]
        for i in range(4)
    ]
    central = full[:3, :3].ravel()
    norm = Normalize(vmin=np.nanmin(central), vmax=np.nanmax(central))

    table = ax.table(
        cellText=cell_text,
        rowLabels=DUR_LABELS,
        colLabels=REL_LABELS,
        cellLoc="center",
        loc="center",
        bbox=[0.12, 0.05, 0.80, 0.85],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for i in range(3):
        for j in range(3):
            table[(i + 1, j)].set_facecolor(CMAP(norm(full[i, j])))

    for i in range(3):
        c = table[(i + 1, 3)]
        c.set_facecolor("#f0f0f0")
        c.set_text_props(weight="bold", style="italic")
    for j in range(3):
        c = table[(4, j)]
        c.set_facecolor("#f0f0f0")
        c.set_text_props(weight="bold", style="italic")
    c = table[(4, 3)]
    c.set_facecolor("#e0e0e0")
    c.set_text_props(weight="bold", style="italic")

    for j in range(4):
        table[(0, j)].set_text_props(weight="bold")
    for i in range(1, 5):
        table[(i, -1)].set_text_props(weight="bold")

    ax.set_title(
        f"{cinfo['comparison']} | cluster {cinfo['cluster_id']} "
        f"({cinfo['start_ms']:.0f}–{cinfo['end_ms']:.0f} ms) | "
        f"p = {cinfo['cluster_p_value']:.4f}",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

fig.subplots_adjust(hspace=0.35)
plt.show()
# %%
