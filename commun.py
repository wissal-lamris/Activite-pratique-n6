"""Configuration et fonctions communes aux deux notebooks de l'Activité 6.

- configuration : modèle de base, dossiers, CPU / GPU ;
- lire_jsonl, charger_base, predire, evaluer, sauvegarder / charger les résultats.
"""
import json
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent

from dotenv import load_dotenv  # noqa: E402

load_dotenv(RACINE / ".env")
# Le modèle (~3 Go) est téléchargé dans le dossier du projet (sur D:), pas dans le cache par défaut sur C:
os.environ.setdefault("HF_HOME", str(RACINE / "modeles_hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# ------------------------------------------------------------------ configuration
BASE = os.getenv("MODELE_BASE", "Qwen/Qwen2.5-1.5B-Instruct")   # PC lent : "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_FILE = RACINE / "donnees" / "train.jsonl"
VAL_FILE = RACINE / "donnees" / "val.jsonl"
ADAPTATEUR = RACINE / "adaptateur"           # adaptateur LoRA (matrices A et B)
FUSIONNE = RACINE / "modele_fusionne"        # modèle de base + adaptateur fusionnés
CHECKPOINTS = RACINE / "checkpoints"
RESULTATS = RACINE / "resultats"
RESULTATS.mkdir(exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
# bfloat16 seulement sur les GPU récents (Ampere et plus). Le T4 de Colab n'en a pas : float32.
BF16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
dtype = torch.bfloat16 if BF16 else torch.float32
CLES = ["categorie", "priorite", "bloquant"]


def lire_jsonl(chemin) -> list[dict]:
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def charger_base(source=BASE):
    """Retourne (tokenizer, modèle) depuis le modèle de base ou un modèle fusionné."""
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(device)
    mod.eval()
    return tok, mod


def predire(model, tokenizer, messages_prompt, max_new_tokens=64) -> str:
    """Génère la réponse du modèle avec le chat template (comme à l'entraînement), en décodage glouton."""
    texte = tokenizer.apply_chat_template(messages_prompt, tokenize=False, add_generation_prompt=True)
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        sortie = model.generate(**entree, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    nouveaux = sortie[0][entree["input_ids"].shape[1]:]          # seulement les nouveaux tokens
    return tokenizer.decode(nouveaux, skip_special_tokens=True).strip()


def lire_json(brut: str):
    """Renvoie (objet, strict) : strict=True si la sortie est un JSON pur, False s'il a fallu enlever ```json."""
    try:
        obj = json.loads(brut)
        return (obj, True) if isinstance(obj, dict) else (None, False)
    except Exception:
        pass
    nettoye = brut.replace("```json", "").replace("```", "").strip()
    try:
        obj = json.loads(nettoye)
        return (obj, False) if isinstance(obj, dict) else (None, False)
    except Exception:
        return None, False


def evaluer(model, tokenizer, exemples, nom="", afficher_erreurs=7) -> dict:
    """Mesure la qualité de classification sur un jeu d'exemples.

    - json_valide        : la sortie est un JSON pur (parsing strict, comme l'exige un programme) ;
    - json_recuperable   : JSON lisible après avoir retiré d'éventuelles balises ```json ;
    - categorie / priorite / bloquant : exactitude de chaque champ (sur les JSON récupérables) ;
    - exact              : les trois champs corrects à la fois ;
    - champs_en_trop     : réponses qui ajoutent des champs non demandés.
    """
    n = len(exemples)
    ok = {"json_valide": 0, "json_recuperable": 0, "categorie": 0, "priorite": 0, "bloquant": 0,
          "exact": 0, "champs_en_trop": 0}
    details = []
    for ex in exemples:
        msgs = ex["messages"]
        attendu = json.loads(msgs[-1]["content"])
        brut = predire(model, tokenizer, msgs[:-1])
        pred, strict = lire_json(brut)
        bons = {k: (pred or {}).get(k) == attendu[k] for k in CLES}
        if pred is not None:
            ok["json_recuperable"] += 1
            ok["json_valide"] += strict
            ok["champs_en_trop"] += bool(set(pred) - set(CLES))
            for k in CLES:
                ok[k] += bons[k]
            ok["exact"] += all(bons.values())
        details.append({"tache": msgs[1]["content"], "obtenu": brut, "attendu": attendu,
                        "json_strict": strict, "correct": pred is not None and all(bons.values())})

    res = {k: v / n for k, v in ok.items()}
    print(f"\n=== {nom} ({n} exemples) ===")
    for cle, libelle in [("json_valide", "JSON valide (strict)"), ("json_recuperable", "JSON récupérable"),
                         ("categorie", "catégorie correcte"), ("priorite", "priorité correcte"),
                         ("bloquant", "bloquant correct"), ("exact", "correspondance exacte"),
                         ("champs_en_trop", "champs en trop")]:
        print(f"  {libelle:<24}: {res[cle]:.0%}")
    erreurs = [d for d in details if not d["correct"]]
    for d in erreurs[:afficher_erreurs]:
        print(f"  ✗ {d['tache']}\n      obtenu  : {d['obtenu'][:160]!r}\n"
              f"      attendu : {json.dumps(d['attendu'], ensure_ascii=False)}")
    res["details"] = details
    return res


def sauvegarder_resultats(res: dict, nom: str):
    chemin = RESULTATS / f"{nom}.json"
    chemin.write_text(json.dumps({"modele_base": BASE, **res}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Résultats enregistrés dans resultats/{chemin.name}")


def charger_resultats(nom: str) -> dict:
    chemin = RESULTATS / f"{nom}.json"
    if not chemin.exists():
        raise FileNotFoundError(f"resultats/{chemin.name} introuvable : exécutez d'abord le notebook 01.")
    return json.loads(chemin.read_text(encoding="utf-8"))
