# Corpus documentaire revu de Marrakech

Ce corpus de préparation contient 16 synthèses éditoriales pour les trois sites du pilote. Une copie adaptée à l’affichage et contrôlée est maintenant installée dans `hybrid-v1/extensions/marrakech/corpus`, avec le corpus parisien conservé séparément. Les mesures réelles de Qwen et de l’agent sont décrites dans [la livraison](../../docs/DELIVERY_2026-12-03.md).

## Reproduire

Depuis la racine du workspace :

```powershell
python morocco-marrakech-v1\build_reviewed_corpus.py
python morocco-marrakech-v1\evaluate_reviewed_corpus.py
```

Ces commandes utilisent Python standard et SQLite FTS5. Le lanceur `py` ne trouve pas d’interpréteur dans l’environnement de cette session ; `python` résout Python 3.11.9 et a permis ces contrôles. La configuration historique du projet mentionne Python 3.13.2 ; aucune installation n’a été changée.

Les scripts vérifient les fichiers d’origine, l’unicité des extraits, les références de revue, les offsets et les empreintes. Un fichier généré modifié empêche son remplacement automatique. L’index BM25 temporaire est supprimé à la fin du contrôle. Le code de recherche est celui de `hybrid-v1/hybrid.py`, avec filtrage explicite par site ; aucun alias marocain n’est ajouté à l’application.

## Résultats du contrôle lexical

| Indicateur | Résultat |
|---|---:|
| Questions de contrôle | 21 |
| Questions avec preuves annotées | 17 |
| Cas d’absence ou de clarification, non scorés automatiquement | 4 |
| Recall@5 moyen | 1,000 |
| nDCG@5 moyen | 0,888 |
| MRR@10 moyen | 0,865 |
| Passages | 16 |
| Fichiers d’origine conservés et contrôlés, avec archive du code antérieur | 63 |

Les résultats détaillés sont dans [lexical-control.json](results/lexical-control.json). Les [réponses attendues](results/control-answers.md) sont des cibles éditoriales, pas des sorties du modèle. Le petit ensemble a été écrit à partir des faits retenus ; ce n’est pas un test réservé indépendant. Avec seulement cinq ou six passages par site, Recall@5 peut être élevé même quand le premier résultat est imparfait.

## Citations et intégration

Les citations exactes pointent vers la synthèse éditoriale : il ne faut pas lui attribuer l’URL Wikipédia comme si ses phrases y figuraient littéralement. `documents.jsonl` porte le type `reviewed_editorial`. `provenance.json` relie chaque passage à la révision originale, à un extrait conservé avec offsets et aux références externes. [ATTRIBUTIONS.md](corpus/ATTRIBUTIONS.md) précise les modifications et les droits.

Les contrôles de ce dossier mesurent la recherche lexicale. Des essais séparés ont mesuré la génération, l’agent MCP, le filtrage des villes et le reclassement. Une évaluation visuelle expérimentale de Marrakech est également disponible dans le [guide de test](../../docs/TESTER.md). L’instruction d’embedding a été généralisée au patrimoine. Les empreintes du texte des requêtes invalident les anciennes requêtes encodées et conservent la compatibilité des vecteurs documentaires parisiens.
