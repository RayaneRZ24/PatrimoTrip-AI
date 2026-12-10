# Lancer et vérifier la livraison locale

Ouvrir PowerShell à la racine du projet. Le code est dans `hybrid-v1`, le pilote dans `morocco-marrakech-v1` et les expériences dans `experiments`. Sur une nouvelle machine, suivre le [guide d’installation](../hybrid-v1/docs/SETUP.md) avant les essais avec les modèles.

## Utiliser l’application

```powershell
python hybrid-v1/app_local.py --open
```

Le lanceur `hybrid-v1/Start-PatrimoTrip.ps1` choisit Python lorsqu’il est disponible. Dans cette session, `python` correspond à Python 3.11.9 et l’environnement de vision fonctionne avec Python 3.13.2. Le lanceur `py` n’était pas correctement enregistré ; aucune configuration globale Python n’a été remplacée.

## Contrôles sans nouvelle inférence

```powershell
python -m unittest discover -s hybrid-v1 -v
python -m unittest discover -s morocco-marrakech-v1 -v
python -m unittest discover -s experiments/marrakech -p "test*.py" -v
python morocco-marrakech-v1/build_reviewed_corpus.py
python morocco-marrakech-v1/evaluate_reviewed_corpus.py
```

Ces commandes sont aussi regroupées dans `scripts/Check-Project.ps1`. Le corpus parisien et sa politique visuelle restent figés. Les originaux du code avant intégration sont vérifiés dans `backups/2026-12-03-before-integration` lorsqu’un fichier de travail a changé. Le compteur de 63 désigne donc les originaux conservés, et non 63 fichiers de travail restés inchangés après développement.

L’extension documentaire installée est dans `hybrid-v1/extensions/marrakech/corpus`. `experiments/marrakech/integrate.py` permet de la reconstruire à partir du corpus revu, avec contrôle des empreintes. Les rapports d’expérience décrivent la version exécutée ; une reconstruction ultérieure doit être suivie des contrôles appropriés.

## Mesures avec modèles locaux

Fermer les autres évaluations utilisant llama.cpp et choisir un nom de rapport encore inexistant :

```powershell
python experiments/marrakech/evaluate_generation.py --stage reproduction --extension --adversarial --agent
python hybrid-v1/verify_release.py --models
```

Le premier contrôle utilise le vrai Qwen pour les réponses et l’agent, puis arrête le serveur qu’il a lancé. Le second vérifie une photo parisienne déjà connue ; il ne mesure pas la précision sur de nouvelles photographies. Les rapports conservent le modèle, les empreintes de code et de prompt, les citations, les latences et les ressources globales observées.

L’adaptation du reranker se reproduit avec les commandes de son [README](../experiments/reranker/README.md). Ses checkpoints sont expérimentaux et ne remplacent pas le classement de l’application.

## Navigateur

Les tests ont utilisé Edge sans fenêtre et Playwright 1.65.3 installé uniquement dans `tmp/browser-tools`. Cet outil n’est pas nécessaire pour utiliser l’application. Sur ce PC, les commandes de contrôle sont :

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) "tmp/browser-tools"
python hybrid-v1/tests/browser_smoke.py --browser-path "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
python hybrid-v1/tests/browser_marrakech_report.py --browser-path "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
```

Le premier test simule les écrans d’inférence et utilise réellement MCP pour les parcours. Le second affiche la réponse réelle enregistrée de l’agent sur la Bahia, sans nouvelle inférence. Les captures sont dans `hybrid-v1/.app-state/ui-check`.

## Retour à la version précédente

Fermer l’application, puis restaurer uniquement les fichiers de code, d’interface et de documentation depuis le dossier de sauvegarde et retirer l’extension documentaire nouvellement installée. Conserver `models`, `results`, `.visual-venv` et `.app-state/trips`. Le manifeste de sauvegarde identifie précisément les fichiers antérieurs ; aucune restauration automatique ni suppression de données utilisateur n’est déclenchée par cette livraison.
