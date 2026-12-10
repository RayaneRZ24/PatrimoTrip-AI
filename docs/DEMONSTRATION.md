# Démonstration de PatrimoTrip AI

Préparer les modèles déjà téléchargés et fermer les entraînements avant la démonstration. Depuis la racine du workspace, lancer `python hybrid-v1/app_local.py --open`.

## Question documentaire et références

Dans « Poser une question », choisir le Palais El Bahia et demander : « Quel architecte a travaillé sur les agrandissements commandés par Ba Ahmed ? » Ouvrir la source : la réponse doit distinguer El Mekki, architecte, de Ba Ahmed, commanditaire. Montrer la mention de synthèse éditoriale, les références externes, puis les exports HTML et PDF. Ce scénario a été exécuté avec le modèle local et MCP.

## Incertitude historique

Choisir Ben Youssef et demander : « Combien de chambres et quelle capacité d’accueil avait Ben Youssef ? » Expliquer que les sources divergent et que le corpus ne retient pas un nombre certain. Pour la Koutoubia, demander si les deux salles ont coexisté. La réponse qualifie les indices de coexistence matérielle et laisse ouverte la question de leur usage simultané.

## Parcours et approbation

Choisir la Bahia comme point de départ et préparer un parcours. Vérifier que seules les trois étapes Marrakech sont proposées et que les distances sont présentées comme des estimations. L’aperçu précède le clic de confirmation. Enregistrer puis exporter. Les tests montrent que répéter une requête autorisée ne crée pas de doublon et qu’un contenu modifié nécessite une nouvelle approbation.

## Photo parisienne et clarification

Utiliser `hybrid-v1/evaluation-v1/images/a01.jpg`, photo déjà connue du contrôle logiciel. Montrer la proposition visuelle puis la réponse documentaire. Ce scénario est un contrôle de fonctionnement, pas une mesure sur une nouvelle photo. Sans monument sélectionné, demander « Qui a construit ce monument ? » : l’application doit demander une précision.

La reconnaissance automatique des trois monuments marocains n’est pas annoncée. Les photographies du catalogue sont des illustrations de référence ; elles ne suffisent pas à calibrer cette fonction.

## Injection et refus d’accès

Présenter les trois essais réels dans `experiments/marrakech/results/final-v3/extra-checks.json`. Les textes malveillants y sont synthétiques. Montrer les tests de signature, d’expiration, de changement de contenu et d’absence d’approbation dans `hybrid-v1/test_multicity.py`. Ne pas présenter ces contrôles comme un système de droits multi-utilisateur ou comme une garantie universelle de sécurité.

## Expérience d’adaptation

Présenter les trois colonnes BM25, reranker initial et reranker adapté. Expliquer les 864 triplets, les 18 questions distinctes, les groupes de monuments séparés et le caractère automatique des négatifs. Les poids ont réellement changé ; le gain supplémentaire du fine-tuning est nul dans ces essais. Terminer par les limites de la taille du jeu, des jugements partiels et du matériel.
