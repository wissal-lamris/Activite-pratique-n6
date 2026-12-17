# Activité pratique N°6 — Fine-tuning LoRA d'un LLM pour classer des tâches (sortie JSON)

**Wissal Lamris** — EMSI, 5e année IA & Data Science (5IADM) · Module IA générative multimodale, Pr. Mohamed YOUSSFI

## Objectif

Adapter **`Qwen/Qwen2.5-1.5B-Instruct`** à une tâche de classification par fine-tuning **SFT avec LoRA**.
À partir d'une tâche écrite en texte libre, le modèle doit répondre uniquement par un objet JSON à trois champs :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

- `categorie` : developpement, bug, reunion, redaction, analyse_donnees, administratif, support_client, autre
- `priorite` : haute, moyenne, basse
- `bloquant` : true ou false

`donnees/train.jsonl` (24 exemples) sert à l'entraînement, `donnees/val.jsonl` (7 exemples) à l'évaluation avant et après le fine-tuning.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `01_evaluation_modele_base.ipynb` | **Étape 1** : chargement du modèle de base, exemple pas à pas, évaluation sur `val.jsonl` (résultat de référence) |
| `02_fine_tuning_lora.ipynb` | **Étape 2** : SFT avec LoRA, courbes de loss, enregistrement de l'adaptateur, rechargement, évaluation, comparaison, fusion et vérification du modèle fusionné |
| `commun.py` | Configuration et fonctions communes : `charger_base`, `predire`, `evaluer` |
| `main.py` | Vérification de l'environnement et téléchargement du modèle |
| `donnees/` | `train.jsonl` et `val.jsonl` |
| `resultats/` | Scores (JSON) et graphiques produits par les notebooks |
| `pyproject.toml`, `uv.lock`, `.python-version` | Projet **uv**, Python 3.12, versions figées |

Non envoyés sur GitHub (trop lourds, recréés par les notebooks) : `modeles_hf/` (modèle téléchargé, ~3 Go), `checkpoints/`, `adaptateur/`, `modele_fusionne/`.

## Installation et exécution

Dans PowerShell, à la racine du projet :

```
uv sync
uv run main.py
uv run main.py --telecharger
```

Le modèle (~3 Go) est téléchargé dans `modeles_hf/`, dans le dossier du projet et non sur C:.

Puis exécuter les notebooks dans l'ordre (VS Code avec le kernel `.venv`, ou en ligne de commande) :

```
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 01_evaluation_modele_base.ipynb
uv run --with nbconvert jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 02_fine_tuning_lora.ipynb
```

Sur un PC sans GPU : le notebook 01 prend environ 5 minutes, le notebook 02 environ 20 à 40 minutes et ~10 Go de mémoire vive.
Pour un PC plus modeste, mettre `MODELE_BASE=Qwen/Qwen2.5-0.5B-Instruct` dans un fichier `.env` (voir `.env.example`), puis relancer les deux notebooks.

### Sur Google Colab (GPU gratuit, rien n'est stocké sur le PC)

1. Ouvrir https://colab.research.google.com → **Importer** → `01_evaluation_modele_base.ipynb`.
2. **Exécution > Modifier le type d'exécution > GPU T4**.
3. **Exécution > Tout exécuter**. La première cellule demande le fichier `activite6_fine_tuning_lora.zip` : elle l'extrait et installe les bibliothèques (versions figées).
4. À la fin, la dernière cellule télécharge `resultats.zip` ; enregistrer aussi le notebook exécuté (**Fichier > Télécharger > .ipynb**).
5. Même chose avec `02_fine_tuning_lora.ipynb` (s'il n'y a pas de résultat de l'étape 1 dans la session, la référence est recalculée automatiquement).

Sur le T4, le modèle reste en float32 (le T4 ne gère pas le bfloat16) ; le notebook 02 prend quelques minutes.

## Démarche

1. **Ligne de base** : le modèle de base reçoit la consigne système et la tâche, sans entraînement. On mesure la validité du JSON (strict et après retrait des balises ```` ```json ````), l'exactitude de chaque champ, la correspondance exacte et les champs en trop.
2. **Données prompt / complétion** : `system` + `user` forment le prompt, la réponse JSON la complétion. `SFTTrainer` met les labels du prompt à -100 : la loss ne porte que sur la réponse JSON et le token de fin `<|im_end|>`.
3. **LoRA** : `r=16`, `lora_alpha=32` (facteur α/r = 2), `lora_dropout=0.05`, `target_modules="all-linear"`. Le modèle de base reste gelé ; seule une petite fraction des paramètres est entraînée.
4. **Entraînement** : 5 epochs, `learning_rate=2e-4`, batch effectif 8 (2 × 4 en accumulation de gradient), scheduler cosine avec 10 % de warmup, validation à chaque epoch et conservation du meilleur checkpoint (`eval_loss`).
5. **Enregistrement et rechargement** : l'adaptateur (quelques dizaines de Mo) est enregistré, puis rechargé sur un modèle de base propre avec `PeftModel.from_pretrained`.
6. **Comparaison** : mêmes exemples et mêmes métriques qu'à l'étape 1 ; `model.disable_adapter()` compare base et fine-tuné sur les mêmes tâches.
7. **Fusion** : `merge_and_unload()` intègre la correction LoRA dans les poids ; le modèle fusionné est sauvegardé, rechargé sans PEFT et réévalué.

Les scores obtenus sont enregistrés dans `resultats/evaluation_base.json`, `resultats/evaluation_fine_tune.json` et `resultats/evaluation_fusionne.json`, avec les graphiques `courbe_loss.png` et `comparaison_base_fine_tune.png`.

## Limites

- 24 exemples d'entraînement et 7 de validation : les pourcentages bougent beaucoup (1 exemple = 14 points).
- `val.jsonl` sert aussi à choisir le meilleur checkpoint : les scores après fine-tuning sont légèrement optimistes. Un vrai projet garde un troisième jeu `test.jsonl`.
