# PatrimoTrip AI

Projet de fin de module **IA Générative Visuelle/Textuelle**. L’application locale aide à explorer le patrimoine de Paris et de Marrakech et à préparer une promenade.

- 13 monuments, dont 10 à Paris et 3 à Marrakech. Proposition à partir d’une photographie à Paris et sélection manuelle dans les deux villes.
- Questions historiques avec extraits et références, fiche de monument et export PDF.
- Parcours d’une seule ville, estimation de marche, aperçu, confirmation avant enregistrement via MCP et export JSON.

## Démarrer

Préparer Python, llama.cpp et les modèles à l’aide du [guide d’installation](hybrid-v1/docs/SETUP.md). Depuis la racine de ce projet, sous Windows :

```powershell
python hybrid-v1/app_local.py --open
```

Le projet utilise Qwen3.5-4B, Qwen3-Embedding-0.6B et DINOv2. Les inférences tournent sur le PC. Lorsque le port d’embeddings 8081 est pris, l’application essaie 18081. Les ports et le dossier des deux fichiers GGUF sont configurables.

## Vérifier et reproduire

```powershell
.\scripts\Check-Project.ps1
python hybrid-v1/verify_release.py --models
```

Le second contrôle évalue une photo connue de la tour Eiffel avec les vrais modèles. Consulter le [guide de reproduction](docs/REPRODUCE.md), le [scénario de démonstration](docs/DEMONSTRATION.md), le [périmètre](docs/LIMITS.md) et le [protocole du reranker](experiments/reranker/README.md).

Le reranker ajusté est expérimental. Sur les 17 questions annotées de Marrakech, le nDCG@5 est de 0,888 pour BM25 et de 0,962 pour chacun des rerankers initial et adapté. Le classement livré utilise la configuration de production.

L’archive source et le dépôt excluent les poids des modèles, les parcours personnels et les caches d’inférence. Les documents du corpus et les photographies sont accompagnés de leur provenance.
