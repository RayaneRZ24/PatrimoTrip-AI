# Adaptation locale et comparaison du reranker

Deux expériences ont réellement adapté `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` sur le processeur. Le modèle public Apache-2.0 est figé dans `models/mmarco-minilm/provenance.json`. Le code utilise Transformers avec des fichiers locaux et sans code distant. Références : [fiche du modèle](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), [documentation de l’entraînement des cross encoders](https://sbert.net/docs/cross_encoder/training_overview.html).

## Données et séparation

Six monuments sont utilisés pour l’entraînement : Eiffel, Louvre, Arc de Triomphe, Sacré-Cœur, Invalides et Concorde. Notre-Dame et Garnier servent à la validation ; Panthéon et Sainte-Chapelle au test. Les documents sources sont disjoints entre ces groupes. Marrakech n’est pas utilisé dans l’entraînement.

Le pilote compte 144 triplets, l’expérience étendue 864. Tous deux partent de 18 questions distinctes. Les positives conservent les extraits annotés connus ; les négatifs sont des passages d’autres monuments du même groupe, sélectionnés lexicalement et filtrés. Il s’agit d’une construction automatique avec ancrage dans les sources, pas de 864 annotations expertes indépendantes. Les licences, URL et attributions sont conservées dans les jeux et leurs fichiers ATTRIBUTIONS.

Les évaluations reposent sur de petites listes de candidats et des annotations partielles. Les six questions parisiennes du groupe de test proviennent d’un ensemble de développement existant ; elles ne constituent pas un test inédit indépendant du projet. Le transfert Marrakech utilise les 17 questions annotées du pilote documentaire.

L’audit ultérieur vérifie la provenance et la séparation de chacun des 864 triplets et consigne une relecture sémantique par l’assistant des 30 preuves positives et de 36 paires négatives. Le cas `Q193193-2` contient une preuve partielle sur le vitrage. En retirant ce cas du calcul sur les cinq questions parisiennes restantes, les trois méthodes obtiennent les mêmes scores. Ces cinq résultats ne modifient pas l’expérience originale. [Notes de relecture](annotation_review.json) · [Rapport d’audit](results/expanded-v2/annotation-audit.json)

## Entraînement

Seuls le dernier bloc de l’encodeur et la tête de classement sont adaptés : 1 922 689 paramètres. La perte est `softplus(score_négatif - score_positif)`, avec AdamW, learning rate 1e-5, batch de quatre triplets, longueur maximale de 192 tokens et graine 42. Le pilote effectue deux époques, l’expérience étendue une époque. Le meilleur checkpoint est choisi sur nDCG@5 en validation, jamais sur le test Marrakech.

Les empreintes des paramètres avant et après confirment une modification réelle des poids. Les modèles adaptés sont dans `results/pilot-v1/adapted` et `results/expanded-v2/adapted`. Ils restent locaux et ne sont pas activés par défaut dans l’application.

## Résultats

Sur les 17 questions Marrakech, nDCG@5 passe de 0,888 avec BM25 à 0,962 avec le reranker initial. Le reranker adapté obtient aussi 0,962. MRR@10 vaut respectivement 0,865, 0,953 et 0,953. Aucun gain supplémentaire du fine-tuning n’est établi ; les scores ne mesurent pas directement la vérité des réponses.

Le rapport détaillé de l’expérience étendue est [report.json](results/expanded-v2/report.json), son transfert [marrakech-transfer.json](results/expanded-v2/marrakech-transfer.json). Les poids ne sont pas nécessaires pour lire ces résultats. Les durées observées dépendent du PC et ne sont pas des garanties de performance.

## Reproduire sur le PC

Les versions utilisées sont dans `requirements-observed.txt` ; PyTorch est une construction CPU. Les dépendances expérimentales sont séparées de l’application, qui utilise principalement Python standard et son environnement visuel existant. Aucun paquet global n’a été installé pour l’entraînement pendant cette reprise.

Depuis la racine, avec des noms de sortie nouveaux pour conserver les rapports existants :

```powershell
python experiments/reranker/acquire_model.py
python experiments/reranker/prepare_data.py --expanded --output experiments/reranker/data-reproduction
python experiments/reranker/train_evaluate.py --run reproduction --data data-reproduction --negatives 48 --epochs 1
python experiments/reranker/evaluate_transfer.py --checkpoint experiments/reranker/results/reproduction/adapted --run reproduction
```

Exécuter l’entraînement et les inférences lourdes séparément. Le script d’acquisition réutilise un modèle déjà vérifié ; il refuse les fichiers différents ou incomplets. Les modèles de génération et les parcours utilisateur ne sont pas modifiés par ces expériences.
