# PatrimoTrip AI et les attentes du projet de matière

Cette note décrit l’état initial avant l’implémentation du 3 décembre. Les travaux réalisés, les mesures et les limites actuelles sont dans [la livraison](DELIVERY_2026-12-03.md).

Revue du 3 décembre 2026. PatrimoTrip AI reprend la logique de l’assistant proposé par le professeur, en remplaçant la maintenance par la découverte du patrimoine. Le prototype local est déjà substantiel. Les principaux écarts portent sur l’adaptation mesurée d’un composant, la recherche multimodale dans les documents, les scénarios de sécurité et la présentation reproductible des résultats.

## Ce que précise le document du professeur

Le [PDF MaintiDoc](<../Projet IA Générative Multi Modale V2.pdf>) présente un exemple complet : question et photo, preuves documentaires, consultation d’un historique MCP et création après approbation. Les pages 2–3 présentent une architecture et des choix possibles. Les pages 4 et 9 mettent particulièrement en avant l’adaptation ciblée d’un composant et une comparaison avant/après. Le PDF est un exemple de projet ; il ne donne pas ici un barème permettant de certifier quelles bibliothèques sont obligatoires dans un autre sujet.

Pour PatrimoTrip, un parcours culturel préparé puis enregistré constitue une transposition cohérente du ticket approuvé. La fiche de cadrage doit expliquer cette correspondance et ses différences.

## Comparaison avec les fichiers présents

| Axe du PDF | État observé dans PatrimoTrip | Travail utile pour le dossier final |
|---|---|---|
| Cadrage et architecture, pp. 1–3 et 9 | Guides et architecture dans `hybrid-v1/docs` ; dix monuments de Paris | Présenter les utilisateurs, le scénario principal et la transposition ticket → parcours |
| Corpus et provenance, p. 3 | Corpus Paris : 30 documents et 840 passages ; pilote Marrakech : trois instantanés et trois photos | Documenter les unités documentaires, versions, droits et exclusions ; distinguer les photographies de reconnaissance des figures documentaires |
| Vision et recherche multimodale, pp. 3–4 | DINOv2 pour les références photographiques, VLM pour l’analyse, BM25 et embeddings pour le texte | La reconnaissance d’un monument suivie d’un RAG textuel ne constitue pas encore une recherche de pages et figures dans un corpus PDF ; préciser le périmètre choisi |
| Fusion et reclassement, p. 3 | Expériences BM25, dense, RRF et reclassement génératif dans `hybrid.py` et `run_local.py` | Le reclassement par prompt n’est pas un reranker adapté ; comparer les méthodes sur les mêmes exemples |
| Fine-tuning ciblé, p. 4 | Le README indique explicitement qu’aucun fine-tuning n’est effectué | Écart prioritaire si l’adaptation est attendue : entraîner un petit composant adapté au matériel puis mesurer son effet, même nul |
| Orchestration, pp. 2–4 | Agent borné et outils MCP locaux ; implémentation Python propre au projet | LangChain et LangGraph ne figurent pas dans le code inspecté ; justifier le choix existant et vérifier leur caractère obligatoire avant une réécriture |
| Sorties structurées et prompts, p. 5 | Schémas JSON, validations et prompts présents dans les fichiers Python | Rendre les versions de prompts faciles à retrouver et relier chaque expérience au code, modèle, index et configuration utilisés ; Pydantic n’est pas utilisé dans les fichiers inspectés |
| Validation humaine, p. 4 | Brouillon côté serveur, confirmation et outil `save_trip` ; l’agent n’enregistre pas directement | Le serveur MCP reçoit un booléen `confirmed` ; il n’exige pas de jeton lié au contenu et à l’utilisateur. Les sauvegardes créent de nouveaux identifiants, sans idempotence explicite : tester et renforcer ces garanties si retenues |
| Contrôle d’accès, pp. 3 et 6 | Application sur 127.0.0.1, contrôle Host/Origin et jeton pour les écritures HTTP | Il n’y a pas de filtrage documentaire par utilisateurs et groupes comparable à MaintiDoc ; définir le périmètre local mono-utilisateur et démontrer les refus pertinents |
| Injections et incertitudes, pp. 5–7 | Abstention, rôles historiques et références contrôlés ; documents traités comme données dans les prompts | Construire des scénarios adverses propres aux documents, images et réponses MCP ; démontrer les refus, pas seulement la présence d’une instruction |
| Évaluation, pp. 7–8 | Scripts et rapports distincts pour photo, recherche, abstention et profils | Consolider exactitude, soutien des affirmations, erreurs d’outils, latences médiane/p95 et mémoire ; distinguer tests simulés et inférences réelles |
| Reproductibilité et MLOps, p. 8 | Empreintes, modèles figés, scripts locaux et archives de rapports | Docker Compose, MLflow et CI ne figurent pas dans le paquet inspecté ; préparer un lancement reproductible et une traçabilité des expériences, en explicitant les écarts à l’exemple |
| Livrables et soutenance, pp. 9–10 | Guides, prototype et exports existants | Préparer les six livrables et une démonstration incluant succès, ambiguïté, injection, refus et approbation |

Le nombre de 119 tests réussis vient du contexte transmis et d’une vérification antérieure. Il n’est pas un nouveau résultat de cette revue. Le contrôle ajouté pour Marrakech mesure uniquement la préparation du corpus et la recherche lexicale.

## Priorités proposées

1. **Stabiliser un périmètre démontrable.** Achever les trois sites du pilote, leurs preuves et leurs tests avant d’étendre les villes. Ajouter des monuments ne remplace pas les expériences demandées.
2. **Préparer l’expérience d’adaptation.** Définir un petit reranker, des questions, des passages pertinents et des négatifs difficiles. L’exemple propose 800–1 500 triplets et trois comparaisons : sans reranker, reranker initial, reranker adapté. Ce volume est un repère du sujet, pas un jeu déjà disponible dans PatrimoTrip.
3. **Éviter les fuites entre ensembles.** Séparer par document source et, lorsque possible, par monument. Des découpages du même article ou des paraphrases des mêmes passages ne doivent pas se retrouver de part et d’autre du test réservé.
4. **Mesurer sur le PC cible.** Conserver les modèles lourds chargés successivement ; comparer le gain de pertinence au coût mémoire et à la latence. L’exemple évoque 24 Go de VRAM comme hypothèse, contre 4 Go annoncés ici. Aucun bénéfice d’entraînement ni de performance n’est présumé.
5. **Consolider la soutenance.** Un scénario réussi, une photo ambiguë, une affirmation contradictoire, une injection refusée et un parcours approuvé sont plus probants qu’une longue liste de fonctionnalités.

## Travail documentaire réalisé dans cette reprise

La [revue Marrakech](../morocco-marrakech-v1/source-reviews/README.md) distingue les phases de la Bahia et leurs intervenants, conserve les réserves sur sa surface, puis traite les divergences de Ben Youssef. La revue précédente de la Koutoubia a été récupérée depuis GitHub et rapprochée de l’instantané complet.

Le [corpus préparé](../morocco-marrakech-v1/reviewed-rag-v1/README.md) comporte 16 passages avec provenance et 21 questions de contrôle. La recherche BM25 retrouve toutes les preuves annotées dans les cinq premiers résultats sur 17 cas, avec nDCG@5 de 0,888 et MRR@10 de 0,865. Le jeu est petit, conçu à partir de la revue et non réservé. Les réponses attendues sont des cibles éditoriales ; la génération du modèle, ses abstentions et la reconnaissance marocaine restent à évaluer.

L’application et ses données d’origine n’ont pas été modifiées. Aucun envoi sur GitHub n’a été effectué.
