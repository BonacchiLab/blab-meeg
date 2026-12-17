#!/usr/bin/env python3
"""
Busca agressiva por noise-cov / covariance do CA127.
Cobre: várias raízes, várias extensões, vários nomes, e lista por data.
"""
import os
from pathlib import Path
from datetime import datetime

# ---- raízes a varrer (adiciona as que suspeitas) ----
ROOTS = [
    Path("/mnt/data/home/blab/COGITATE"),
    Path("/mnt/data/home/blab"),          # caso esteja fora do COGITATE
    Path("/mnt/data/output"),
    Path("/mnt/data/raws"),
    Path("/mnt/data/raw"),
    Path("/home/blab"),
    Path("/scratch"),
    Path("/tmp"),
]
ROOTS = [r for r in ROOTS if r.exists()]

SUBJ = "CA127"

# ---- o que conta como "cov" (nome OU extensão) ----
PALAVRAS = ["cov", "noise", "erm", "empty"]
EXT_OK  = {".fif", ".h5", ".hdf5", ".npz", ".npy", ".pkl", ".pickle", ".mat"}

# ficheiros de bibliotecas a ignorar (ruído)
IGNORAR = {".venv", "site-packages", "__pycache__", "node_modules", ".git"}

def ignorar(p: Path) -> bool:
    return any(part in IGNORAR for part in p.parts)

def data_mod(p: Path):
    try:
        return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return "?"

def tamanho(p: Path):
    try:
        s = p.stat().st_size
        for u in ["B", "KB", "MB", "GB"]:
            if s < 1024:
                return f"{s:.0f}{u}"
            s /= 1024
        return f"{s:.1f}TB"
    except OSError:
        return "?"

print("=" * 78)
print(" BUSCA AGRESSIVA POR NOISE-COV / COVARIANCE")
print("=" * 78)
print(" Raízes varridas:")
for r in ROOTS:
    print("   -", r)

# ---------- 1) por NOME (qualquer extensão) ----------
print("\n" + "=" * 78)
print(" [1] Ficheiros cujo NOME contém 'cov'/'noise'/'erm'/'empty' (qql extensão)")
print("=" * 78)
hits_nome = []
for root in ROOTS:
    for raiz, dirs, ficheiros in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORAR]
        for f in ficheiros:
            low = f.lower()
            if any(w in low for w in PALAVRAS):
                p = Path(raiz) / f
                hits_nome.append(p)

if hits_nome:
    # ordena por data (mais recente primeiro)
    hits_nome.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    for p in hits_nome[:80]:
        print(f"   {data_mod(p)}  {tamanho(p):>8}  {p}")
    if len(hits_nome) > 80:
        print(f"   ... e mais {len(hits_nome)-80} (mostrei os 80 mais recentes)")
else:
    print("   (nada)")

# ---------- 2) por EXTENSÃO de cov, mesmo sem 'cov' no nome ----------
print("\n" + "=" * 78)
print(" [2] Ficheiros .fif/.h5/.npz/.pkl com o ID do sujeito (CA127) no nome")
print("=" * 78)
hits_subj = []
for root in ROOTS:
    for raiz, dirs, ficheiros in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORAR]
        for f in ficheiros:
            p = Path(raiz) / f
            if p.suffix.lower() in EXT_OK and SUBJ.lower() in f.lower():
                # exclui o que já sabemos (raw, epochs, evoked, ica)
                low = f.lower()
                if any(x in low for x in ["raw", "epochs", "epo", "ave", "ica", "trans"]):
                    continue
                hits_subj.append(p)

if hits_subj:
    hits_subj.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    for p in hits_subj[:80]:
        print(f"   {data_mod(p)}  {tamanho(p):>8}  {p}")
else:
    print("   (nada — ou seja, nenhum ficheiro .fif/.h5/.npz/.pkl do CA127 que não seja raw/epochs/evoked/ica/trans)")

# ---------- 3) TODOS os .fif modificados nos últimos 30 dias ----------
print("\n" + "=" * 78)
print(" [3] .fif do CA127 modificados nos últimos 30 dias (para veres o que geraste)")
print("=" * 78)
import time
agora = time.time()
recentes = []
for root in ROOTS:
    for raiz, dirs, ficheiros in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORAR]
        for f in ficheiros:
            if not f.lower().endswith(".fif"):
                continue
            p = Path(raiz) / f
            if SUBJ.lower() in f.lower() or SUBJ.lower() in str(p).lower():
                try:
                    if agora - p.stat().st_mtime < 30 * 86400:
                        recentes.append(p)
                except OSError:
                    pass
if recentes:
    recentes.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for p in recentes:
        print(f"   {data_mod(p)}  {tamanho(p):>8}  {p}")
else:
    print("   (nada modificado nos últimos 30 dias com CA127 no nome)")

# ---------- 4) estrutura das pastas 'output' e 'raws' ----------
print("\n" + "=" * 78)
print(" [4] Estrutura de pastas 'output' / 'raws' / 'raw' (até 3 níveis)")
print("=" * 78)
for nome in ["output", "raws", "raw"]:
    for root in ROOTS:
        for raiz, dirs, ficheiros in os.walk(root):
            dirs[:] = [d for d in dirs if d not in IGNORAR]
            if Path(raiz).name.lower() == nome:
                base = Path(raiz)
                print(f"\n   --- {base} ---")
                for sub in sorted(base.rglob("*"))[:60]:
                    if sub.is_dir():
                        # só até 3 níveis
                        if len(sub.relative_to(base).parts) <= 3:
                            print(f"      [DIR] {sub}")
                    else:
                        print(f"      {data_mod(sub)}  {tamanho(sub):>8}  {sub}")
                break  # achou um, não continua

# ---------- 5) symlinks rebentados (caso o cov esteja como link) ----------
print("\n" + "=" * 78)
print(" [5] Symlinks rebentados com 'cov' no nome")
print("=" * 78)
broken = []
for root in ROOTS:
    for raiz, dirs, ficheiros in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORAR]
        for f in ficheiros:
            p = Path(raiz) / f
            if p.is_symlink() and not p.exists() and "cov" in f.lower():
                broken.append(p)
if broken:
    for p in broken:
        print(f"   {p}  ->  {os.readlink(p)}")
else:
    print("   (nada)")

print("\n" + "=" * 78)
print(" FIM.")
print("=" * 78)