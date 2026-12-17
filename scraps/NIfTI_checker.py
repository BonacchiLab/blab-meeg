#%%
from pathlib import Path
from blab_meeg.utils.paths import create_output_folders

INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")

SUBJECTS = [
    "CA103", "CA106", "CA107", "CA108", "CA109", "CA112", "CA113",
    "CA114", "CA116", "CA118", "CA121", "CA123", "CA124", "CA125",
    "CA126", "CA127", "CA128", "CA131", "CA132", "CA133", "CA134",
    "CA136", "CA138", "CA139", "CA140", "CA142", "CA144", "CA145",
    "CA146", "CA147", "CA148", "CA150", "CA151", "CA154", "CA158",
    "CA160", "CA163", "CA166", "CA167", "CA169", "CA170", "CA172",
    "CA173", "CA174", "CA176",
    "CB001", "CB002", "CB003", "CB006", "CB008", "CB009", "CB011",
    "CB012", "CB013", "CB015", "CB016", "CB019", "CB020", "CB022",
    "CB023", "CB024", "CB027", "CB028", "CB029", "CB030",
    "CB035", "CB036", "CB038", "CB039", "CB040", "CB041", "CB042",
    "CB044", "CB045", "CB049", "CB050", "CB051", "CB056", "CB060",
    "CB061", "CB063", "CB065", "CB069", "CB071", "CB072", "CB073",
    "CB074", "CB078", "CB081", "CB082", "CB084", "CB085", "CB999",
]

def diagnose(subject):
    paths = create_output_folders(subject=subject, inroot=INROOT)
    sd = paths["freesurfer"] / subject

    checks = {
        "recon-all.done":   (sd / "scripts" / "recon-all.done").exists(),
        "lh.white":         (sd / "surf" / "lh.white").exists(),
        "inner_skull.surf": (sd / "bem" / "inner_skull.surf").exists(),
        "oct6-src.fif":     (sd / "bem" / f"{subject}-oct6-src.fif").exists(),
        "BEM solution":     (sd / "bem" / f"{subject}-5120-5120-5120-bem-sol.fif").exists(),
        "ICA concat":       (paths["03_ica"] / f"{subject}_03_ica_concat_raw.fif").exists(),
    }
    return checks

for s in SUBJECTS:
    c = diagnose(s)
    if not all(c.values()):
        print(f"\n{s}:")
        for k, v in c.items():
            print(f"  {'✓' if v else '✗'} {k}")
# %%
