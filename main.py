"""Vérifie l'environnement de l'Activité 6 et télécharge le modèle de base.

    uv run main.py                -> vérification (versions, données, CPU / GPU)
    uv run main.py --telecharger  -> télécharge Qwen2.5-1.5B-Instruct (~3 Go) dans modeles_hf/
"""
import sys
from importlib.metadata import version

import commun


def main():
    print("Activité pratique N°6 — Fine-tuning LoRA (Qwen2.5-1.5B-Instruct, sortie JSON)\n")
    for paquet in ("torch", "transformers", "peft", "trl", "datasets", "accelerate"):
        print(f"  {paquet:<13}: {version(paquet)}")
    print(f"\n  appareil     : {commun.device} | précision : {commun.dtype}")
    print(f"  modèle       : {commun.BASE}")
    print(f"  cache modèle : {commun.RACINE / 'modeles_hf'}")
    for f in (commun.TRAIN_FILE, commun.VAL_FILE):
        n = len(commun.lire_jsonl(f)) if f.exists() else 0
        print(f"  {'[OK]' if n else '[!!]'} {f.relative_to(commun.RACINE)} : {n} exemples")

    if "--telecharger" in sys.argv:
        from huggingface_hub import snapshot_download
        print(f"\nTéléchargement de {commun.BASE} (une seule fois)...")
        chemin = snapshot_download(commun.BASE)
        print(f"[OK] modèle téléchargé : {chemin}")
    else:
        print("\nÉtape suivante : uv run main.py --telecharger   (télécharge le modèle, ~3 Go)")


if __name__ == "__main__":
    main()
