#%%
from pathlib import Path

INROOT = Path("/mnt/data/home/blab/COGITATE/DATA/COG_MEEG_EXP1_RELEASE")

subjects = sorted(
    p.name for p in INROOT.iterdir()
    if p.is_dir() and p.name.startswith("C")
)

ready = []
for subj in subjects:
    mr_dir = INROOT / subj / f"{subj}__MR"
    rn_dir = INROOT / subj / f"{subj}_RNoise_MEEG"

    has_mri = mr_dir.is_dir() and any(mr_dir.rglob("*"))
    has_empty = rn_dir.is_dir() and any(rn_dir.glob("*.fif"))

    if has_mri and has_empty:
        ready.append(subj)
    else:
        print(f"[skip] {subj}  MRI={has_mri}  empty={has_empty}")

print(f"\nAptos ({len(ready)}/{len(subjects)}):")
for s in ready:
    print(s)
# %%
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
        "CB023", "CB024", "CB027", "CB028", "CB029", "CB030", "CB031",
        "CB035", "CB036", "CB038", "CB039", "CB040", "CB041", "CB042",
        "CB044", "CB045", "CB049", "CB050", "CB051", "CB056", "CB060",
        "CB061", "CB063", "CB065", "CB069", "CB071", "CB072", "CB073",
        "CB074", "CB078", "CB081", "CB082", "CB084", "CB085", "CB999",
    ]
