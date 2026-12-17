# ============================================================
# PIPELINE COMPLETO: EXTRAÇÃO HCP-MMP 1.0 + TABELAS + GRÁFICOS
# ============================================================
import sys
from pathlib import Path
# Adiciona a pasta 'src' ao sistema de busca do Python
sys.path.append(str(Path(__file__).resolve().parents[2]))

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import warnings
import numpy as np
import pandas as pd
import mne
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import seaborn as sns
from blab_meeg.utils.paths import create_output_folders

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURAÇÃO GERAL
# ============================================================
RUN_EXTRACTION = True  # Muda para False se só quiseres refazer os gráficos

INROOT = Path("/mnt/data/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")
OUTROOT = Path("/mnt/data/COGITATE/DATA/COG_MEEG_EXP1_RELEASE_OUTPUT")

# Pasta nova para o HCP-MMP
ANALYSIS_DIR = OUTROOT / "Cohort_Results/Group_Tables/Free_Surfer/roi_analysis_hcp"

CSV_PHASE1 = ANALYSIS_DIR / "Phase1_metrics_HCP.csv"
CSV_PHASE2 = ANALYSIS_DIR / "Phase2_binned_HCP.csv"
CSV_VERTICES = ANALYSIS_DIR / "ROI_vertices_count_HCP.csv"

TABLES_DIR = ANALYSIS_DIR / "summary_tables"
FIG_DIR_1 = ANALYSIS_DIR / "figures_phase1"
FIG_DIR_2 = ANALYSIS_DIR / "figures_phase2"

for d in [ANALYSIS_DIR, TABLES_DIR, FIG_DIR_1, FIG_DIR_2]:
    d.mkdir(parents=True, exist_ok=True)

SUBJECTS = [
    "CA103", "CA106", "CA107", "CA109", "CA112", "CA113", "CA114", 
    "CA116", "CA118", "CA121", "CA123", "CA124", "CA125", "CA126", 
    "CA127", "CA128", "CA131", "CA132", "CA133", "CA134", "CA136", 
    "CA138", "CA139", "CA140", "CA142", "CA144", "CA145", "CA146", 
    "CA147", "CA148", "CA150", "CA151", "CA154", "CA158", "CA160", 
    "CA163", "CA166", "CA167", "CA169", "CA170", "CA172", "CA173", 
    "CA174", "CA176",
    "CB001", "CB002", "CB003", "CB006", "CB011", "CB012", 
    "CB013", "CB015", "CB016", "CB019", "CB020", "CB022", "CB023", 
    "CB027", "CB028", "CB029", "CB030", "CB035", "CB036", "CB038", 
    "CB039", "CB040", "CB041", "CB042", "CB044", "CB045", "CB049", 
    "CB050", "CB051", "CB056", "CB060", "CB061", "CB063", "CB065", 
    "CB069", "CB071", "CB072", "CB073", "CB074", "CB078", "CB081", 
    "CB084", "CB085", "CB999"
]

CATEGORIES = ["faces", "objects", "fonts", "false_fonts"]
DURATIONS  = ["dur_500ms", "dur_1000ms", "dur_1500ms"]
RELEVANCES = ["target", "relevant", "irrelevant"]

# --- LISTA DE ROIs DO HCP-MMP ---
HCP_ROIS = [
    "V1", "V2", "V3", "V4", 
    "LO1", "LO2", "LO3", "MT", 
    "FFC", "VVC", "PIT", 
    "TE1p", "TE2p"
]

DUR_MAP = {"dur_500ms": 0.5, "dur_1000ms": 1.0, "dur_1500ms": 1.5}

# --- DEFINIÇÃO DA ORDEM CATEGÓRICA ---
DUR_ORDER = ["dur_500ms", "dur_1000ms", "dur_1500ms"]
REL_ORDER = ["target", "relevant", "irrelevant"]
CAT_ORDER = ["faces", "objects", "fonts", "false_fonts"]

sns.set_theme(style="whitegrid", context="talk")
PALETTE = "Set1"

# ============================================================
# PARTE 1: EXTRAÇÃO DE DADOS
# ============================================================
def get_duration_sec(dur_str):
    if dur_str == "dur_500ms": return 0.5
    if dur_str == "dur_1000ms": return 1.0
    if dur_str == "dur_1500ms": return 1.5
    return 0.0

def get_time_bins(start, end, bin_size):
    return np.arange(start, end + 1e-6, bin_size)

def process_subject(subject):
    try:
        paths = create_output_folders(subject=subject, inroot=INROOT)
        subjects_dir = paths["freesurfer"]
        stc_dir = subjects_dir / subject / "stcs_mean"
        
        src_file = subjects_dir / subject / "bem" / f"{subject}-oct6-src.fif"
        src = mne.read_source_spaces(src_file, verbose=False)
        
        # --- MUDANÇA PARA O HCP-MMP1 ---
        labels = mne.read_labels_from_annot(subject, parc='HCPMMP1', subjects_dir=subjects_dir)
            
        roi_labels = [l for l in labels if l.name.rsplit('-', 1)[0] in HCP_ROIS]
        
        # Validação rápida (se não encontrou as ROIs, o HCP não foi instalado)
        if not roi_labels:
            raise RuntimeError(f"{subject}: HCP ROIs não encontradas. O atlas foi instalado?")

        roi_names = [l.name for l in roi_labels]
        roi_vertices = {l.name: len(l.vertices) for l in roi_labels}
        roi_vertices["Subject"] = subject

        phase1_rows = []
        phase2_rows = []

        for cat in CATEGORIES:
            for dur in DURATIONS:
                dur_sec = get_duration_sec(dur)
                for rel in RELEVANCES:
                    fname = stc_dir / f"{subject}_stc_{cat}_{dur}_{rel}.h5"
                    if not fname.exists():
                        continue
                        
                    stc = mne.read_source_estimate(fname)
                    tc_array = mne.extract_label_time_course(stc, roi_labels, src, mode='mean', verbose=False)
                    times = stc.times
                    
                    onset_idx = (times >= 0.0) & (times < dur_sec)
                    offset_idx = (times >= dur_sec) & (times < dur_sec + 0.5)
                    
                    for roi_idx, roi_name in enumerate(roi_names):
                        data = tc_array[roi_idx] 
                        
                        # FASE 1
                        onset_data = data[onset_idx]
                        onset_times = times[onset_idx]
                        p_mean = np.mean(onset_data) if len(onset_data) else np.nan
                        p_peak = np.max(onset_data) if len(onset_data) else np.nan
                        p_lat = onset_times[np.argmax(onset_data)] if len(onset_data) else np.nan
                            
                        offset_data = data[offset_idx]
                        offset_times = times[offset_idx]
                        o_mean = np.mean(offset_data) if len(offset_data) else np.nan
                        o_peak = np.max(offset_data) if len(offset_data) else np.nan
                        o_lat = (offset_times[np.argmax(offset_data)] - dur_sec) if len(offset_data) else np.nan
                            
                        phase1_rows.append({
                            "Subject": subject, "ROI": roi_name, "Category": cat, "Duration": dur, "Relevance": rel,
                            "Onset_Mean": p_mean, "Onset_Peak": p_peak, "Onset_Latency": p_lat,
                            "Offset_Mean": o_mean, "Offset_Peak": o_peak, "Offset_Latency": o_lat
                        })
                        
                        # FASE 2
                        if dur_sec <= 0.3:
                            onset_bins = get_time_bins(0, dur_sec, 0.03)
                        else:
                            b1 = get_time_bins(0, 0.3, 0.03)
                            b2 = get_time_bins(0.3, dur_sec, 0.1)
                            onset_bins = np.unique(np.concatenate((b1, b2)))
                            
                        offset_bins = np.unique(np.concatenate((
                            get_time_bins(dur_sec, dur_sec + 0.3, 0.03),
                            get_time_bins(dur_sec + 0.3, dur_sec + 0.5, 0.1)
                        )))
                        
                        for phase, bins in [("Onset", onset_bins), ("Offset", offset_bins)]:
                            for i in range(len(bins) - 1):
                                b_start, b_end = bins[i], bins[i+1]
                                idx = (times >= b_start) & (times < b_end)
                                if np.sum(idx) > 0:
                                    phase2_rows.append({
                                        "Subject": subject, "ROI": roi_name, "Category": cat, "Duration": dur, "Relevance": rel,
                                        "Phase": phase, "Bin_Start": b_start, "Bin_End": b_end, "Mean_Amp": np.mean(data[idx])
                                    })
                                    
        return phase1_rows, phase2_rows, roi_vertices
    except Exception as e:
        print(f"[ERRO] {subject}: {e}")
        return [], [], {}

# ============================================================
# PARTE 2: GERAR TABELAS
# ============================================================
def generate_tables():
    print("1. A gerar tabelas agregadas...")
    df1 = pd.read_csv(CSV_PHASE1)
    df2 = pd.read_csv(CSV_PHASE2)
    
    df1.groupby(["ROI", "Category"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P1_Category.csv", index=False)
    df1.groupby(["ROI", "Category", "Duration"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P1_Cat_Dur.csv", index=False)
    df1.groupby(["ROI", "Category", "Relevance"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P1_Cat_Rel.csv", index=False)
    df1.groupby(["ROI", "Category", "Duration", "Relevance"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P1_Cat_Dur_Rel.csv", index=False)

    df2["Bin_Mid"] = (df2["Bin_Start"] + df2["Bin_End"]) / 2
    df2.groupby(["ROI", "Phase", "Bin_Mid", "Category"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P2_Category.csv", index=False)
    df2.groupby(["ROI", "Phase", "Bin_Mid", "Category", "Duration"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P2_Cat_Dur.csv", index=False)
    df2.groupby(["ROI", "Phase", "Bin_Mid", "Category", "Relevance"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P2_Cat_Rel.csv", index=False)
    df2.groupby(["ROI", "Phase", "Bin_Mid", "Category", "Duration", "Relevance"]).mean(numeric_only=True).reset_index().to_csv(TABLES_DIR / "P2_Cat_Dur_Rel.csv", index=False)
    
    print(f"   -> Tabelas guardadas em: {TABLES_DIR}")
    return df1, df2

# ============================================================
# PARTE 3: GRÁFICOS FASE 1 (BARRAS)
# ============================================================
def plot_phase1(df1):
    print("2. A gerar gráficos da Fase 1 (Barras)...")
    for roi in df1["ROI"].unique():
        roi_df = df1[df1["ROI"] == roi]
        
        # 1. Categoria
        cat_df = roi_df.groupby(["Subject", "ROI", "Category"]).mean(numeric_only=True).reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        fig.suptitle(f"Phase 1: {roi} - Mean Amplitude by Category", fontweight="bold")
        sns.barplot(data=cat_df, x="Category", y="Onset_Mean", ax=axes[0], palette=PALETTE, errorbar="se", order=CAT_ORDER)
        axes[0].set_title("Onset Window (0 to End)"); axes[0].set_ylabel("Mean Amplitude (dSPM)"); axes[0].tick_params(axis='x', rotation=45)
        sns.barplot(data=cat_df, x="Category", y="Offset_Mean", ax=axes[1], palette=PALETTE, errorbar="se", order=CAT_ORDER)
        axes[1].set_title("Offset Window (0 to 500ms)"); axes[1].set_ylabel(""); axes[1].tick_params(axis='x', rotation=45)
        plt.tight_layout(); plt.savefig(FIG_DIR_1 / f"BarPlot_{roi}_Category.png", dpi=300); plt.close()
        
        # 2. Cat x Dur
        cat_dur_df = roi_df.groupby(["Subject", "ROI", "Category", "Duration"]).mean(numeric_only=True).reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
        fig.suptitle(f"Phase 1: {roi} - Mean Amplitude by Category and Duration", fontweight="bold")
        sns.barplot(data=cat_dur_df, x="Category", y="Onset_Mean", hue="Duration", ax=axes[0], palette="viridis", errorbar="se", order=CAT_ORDER, hue_order=DUR_ORDER)
        axes[0].set_title("Onset Window"); axes[0].set_ylabel("Mean Amplitude (dSPM)"); axes[0].tick_params(axis='x', rotation=45)
        sns.barplot(data=cat_dur_df, x="Category", y="Offset_Mean", hue="Duration", ax=axes[1], palette="viridis", errorbar="se", order=CAT_ORDER, hue_order=DUR_ORDER)
        axes[1].set_title("Offset Window"); axes[1].set_ylabel(""); axes[1].tick_params(axis='x', rotation=45); axes[1].legend().remove()
        plt.tight_layout(); plt.savefig(FIG_DIR_1 / f"BarPlot_{roi}_Cat_Dur.png", dpi=300); plt.close()
        
        # 3. Cat x Rel
        cat_rel_df = roi_df.groupby(["Subject", "ROI", "Category", "Relevance"]).mean(numeric_only=True).reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
        fig.suptitle(f"Phase 1: {roi} - Mean Amplitude by Category and Relevance", fontweight="bold")
        sns.barplot(data=cat_rel_df, x="Category", y="Onset_Mean", hue="Relevance", ax=axes[0], palette="muted", errorbar="se", order=CAT_ORDER, hue_order=REL_ORDER)
        axes[0].set_title("Onset Window"); axes[0].set_ylabel("Mean Amplitude (dSPM)"); axes[0].tick_params(axis='x', rotation=45)
        sns.barplot(data=cat_rel_df, x="Category", y="Offset_Mean", hue="Relevance", ax=axes[1], palette="muted", errorbar="se", order=CAT_ORDER, hue_order=REL_ORDER)
        axes[1].set_title("Offset Window"); axes[1].set_ylabel(""); axes[1].tick_params(axis='x', rotation=45); axes[1].legend().remove()
        plt.tight_layout(); plt.savefig(FIG_DIR_1 / f"BarPlot_{roi}_Cat_Rel.png", dpi=300); plt.close()

# ============================================================
# PARTE 4: GRÁFICOS FASE 2 (LINHAS / ERP)
# ============================================================
def plot_phase2(df2):
    print("3. A gerar gráficos da Fase 2 (ERPs)...")
    for roi in df2["ROI"].unique():
        roi_df = df2[df2["ROI"] == roi].copy()
        roi_df["Bin_Mid"] = (roi_df["Bin_Start"] + roi_df["Bin_End"]) / 2
        roi_df["Duration_sec"] = roi_df["Duration"].map(DUR_MAP)
        
        roi_df["Plot_Time"] = roi_df["Bin_Mid"]
        mask_offset = roi_df["Phase"] == "Offset"
        roi_df.loc[mask_offset, "Plot_Time"] = roi_df.loc[mask_offset, "Bin_Mid"] - roi_df.loc[mask_offset, "Duration_sec"]
        
        for phase in ["Onset", "Offset"]:
            phase_df = roi_df[roi_df["Phase"] == phase]
            if phase_df.empty: continue
            x_label = "Time relative to Offset (s)" if phase == "Offset" else "Time from Onset (s)"
            
            # 1. Categorias
            line_cat_df = phase_df.groupby(["Subject", "ROI", "Phase", "Plot_Time", "Category"]).mean(numeric_only=True).reset_index()
            plt.figure(figsize=(10, 5))
            sns.lineplot(data=line_cat_df, x="Plot_Time", y="Mean_Amp", hue="Category", hue_order=CAT_ORDER, palette=PALETTE, marker="o", errorbar="se")
            plt.title(f"{roi} - {phase} - Categories", fontweight="bold"); plt.xlabel(x_label); plt.ylabel("Mean Amplitude (dSPM)")
            plt.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.tight_layout(); plt.savefig(FIG_DIR_2 / f"LinePlot_{roi}_{phase}_Category.png", dpi=300); plt.close()
            
            # 2. Durações
            line_dur_df = phase_df.groupby(["Subject", "ROI", "Phase", "Plot_Time", "Duration"]).mean(numeric_only=True).reset_index()
            plt.figure(figsize=(10, 5))
            sns.lineplot(data=line_dur_df, x="Plot_Time", y="Mean_Amp", hue="Duration", hue_order=DUR_ORDER, palette="viridis", marker="o", errorbar="se")
            plt.title(f"{roi} - {phase} - Durations", fontweight="bold"); plt.xlabel(x_label); plt.ylabel("Mean Amplitude (dSPM)")
            plt.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.tight_layout(); plt.savefig(FIG_DIR_2 / f"LinePlot_{roi}_{phase}_Duration.png", dpi=300); plt.close()
            
            # 3. Relevâncias
            line_rel_df = phase_df.groupby(["Subject", "ROI", "Phase", "Plot_Time", "Relevance"]).mean(numeric_only=True).reset_index()
            plt.figure(figsize=(10, 5))
            sns.lineplot(data=line_rel_df, x="Plot_Time", y="Mean_Amp", hue="Relevance", hue_order=REL_ORDER, palette="muted", marker="o", errorbar="se")
            plt.title(f"{roi} - {phase} - Relevances", fontweight="bold"); plt.xlabel(x_label); plt.ylabel("Mean Amplitude (dSPM)")
            plt.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.tight_layout(); plt.savefig(FIG_DIR_2 / f"LinePlot_{roi}_{phase}_Relevance.png", dpi=300); plt.close()

            # 4. Cat x Dur (Subplots)
            line_cat_dur_df = phase_df.groupby(["Subject", "ROI", "Phase", "Plot_Time", "Category", "Duration"]).mean(numeric_only=True).reset_index()
            g = sns.relplot(data=line_cat_dur_df, x="Plot_Time", y="Mean_Amp", hue="Category", hue_order=CAT_ORDER, col="Duration", col_order=DUR_ORDER, kind="line", palette=PALETTE, marker="o", height=4, aspect=1.2, errorbar="se")
            g.fig.suptitle(f"{roi} - {phase} - Cat x Duration", y=1.05, fontweight="bold")
            for ax in g.axes.flat: ax.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.tight_layout(); plt.savefig(FIG_DIR_2 / f"LinePlot_{roi}_{phase}_Cat_Dur.png", dpi=300, bbox_inches='tight'); plt.close()
            
            # 5. Cat x Rel (Subplots)
            line_cat_rel_df = phase_df.groupby(["Subject", "ROI", "Phase", "Plot_Time", "Category", "Relevance"]).mean(numeric_only=True).reset_index()
            g = sns.relplot(data=line_cat_rel_df, x="Plot_Time", y="Mean_Amp", hue="Category", hue_order=CAT_ORDER, col="Relevance", col_order=REL_ORDER, kind="line", palette=PALETTE, marker="o", height=4, aspect=1.2, errorbar="se")
            g.fig.suptitle(f"{roi} - {phase} - Cat x Relevance", y=1.05, fontweight="bold")
            for ax in g.axes.flat: ax.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.tight_layout(); plt.savefig(FIG_DIR_2 / f"LinePlot_{roi}_{phase}_Cat_Rel.png", dpi=300, bbox_inches='tight'); plt.close()

            # 6. Cat x Dur x Rel (Grid Gigante)
            line_all_df = phase_df.groupby(["Subject", "ROI", "Phase", "Plot_Time", "Category", "Duration", "Relevance"]).mean(numeric_only=True).reset_index()
            g = sns.relplot(data=line_all_df, x="Plot_Time", y="Mean_Amp", hue="Category", hue_order=CAT_ORDER, col="Duration", col_order=DUR_ORDER, row="Relevance", row_order=REL_ORDER, kind="line", palette=PALETTE, marker="o", height=3, aspect=1.5, errorbar="se")
            g.fig.suptitle(f"{roi} - {phase} - Cat x Dur x Rel", y=1.02, fontweight="bold")
            for ax in g.axes.flat: ax.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.tight_layout(); plt.savefig(FIG_DIR_2 / f"LinePlot_{roi}_{phase}_Cat_Dur_Rel.png", dpi=300, bbox_inches='tight'); plt.close()

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    if RUN_EXTRACTION:
        print("A iniciar extração de ROIs (HCP-MMP)...")
        results = Parallel(n_jobs=2, verbose=10)(
            delayed(process_subject)(s) for s in SUBJECTS
        )
        
        all_p1 = [row for p1, p2, v in results for row in p1]
        all_p2 = [row for p1, p2, v in results for row in p2]
        all_v  = [v for p1, p2, v in results if v]
        
        if all_p1: pd.DataFrame(all_p1).to_csv(CSV_PHASE1, index=False)
        if all_p2: pd.DataFrame(all_p2).to_csv(CSV_PHASE2, index=False)
        if all_v:  pd.DataFrame(all_v).to_csv(CSV_VERTICES, index=False)
        print("\nExtração concluída!\n")
    
    df1, df2 = generate_tables()
    plot_phase1(df1)
    plot_phase2(df2)
    print("\n✅ Concluído! Gráficos do HCP-MMP gerados.")