# Revue historique du pilote Marrakech

État au 3 décembre 2026. Les trois instantanés complets ont été relus. La sélection conserve 16 passages sur l’origine, les campagnes de construction, les fonctions et quelques éléments architecturaux. Les faits litigieux et les parties sans recoupement restent exclus du corpus préparé.

## Fichiers utiles

- [Décisions sur la Bahia](BAHIA.md).
- [Décisions sur Ben Youssef](BEN_YOUSSEF.md).
- [Décisions sur la Koutoubia](KOUTOUBIA.md).
- [Références consultées et limites d’accès](sources.json).
- [Décisions structurées et extraits originaux](reviews.json).
- [Questions et réponses attendues](control-questions.json).
- [Corpus préparé et mesure de recherche](../reviewed-rag-v1/README.md).

## Provenance

Les originaux de `text-snapshots/`, les réponses API, les trois photos et l’archive de collecte restent intacts. `original-files.json` conserve les empreintes de 63 fichiers d’origine. Le code Python antérieur à l’intégration est archivé dans `backups/2026-12-03-before-integration` ; les scripts vérifient l’original courant ou cette archive, sans qualifier les fichiers de travail modifiés d’inchangés.

La revue Koutoubia du 11 novembre a été récupérée en lecture seule depuis GitHub dans [imported](imported/PROVENANCE.json). Les dossiers locaux sont des copies extraites, sans dépôt Git local identifié. Aucune modification n’a été envoyée sur GitHub. L’inventaire des 23 candidats n’était pas présent dans ces dossiers locaux ; cette tâche ne le recrée pas.

Les sources externes ont des dates de consultation et des localisateurs. Les notices conservent de très courtes citations de contrôle ; leurs textes intégraux ne sont pas redistribués. Les pages web ne sont pas des révisions figées. Le PDF du rapport marocain a été lu par extraction web, sans téléchargement local ; le PDF de Stockstill et son empreinte héritée n’ont pas été revérifiés. La page historique du site Ben Youssef est bloquée par une vérification anti-robot. La page Habous de 2012 n’est connue que par un extrait indexé et reste une piste complémentaire.

## Portée

Une relecture terminée n’équivaut pas à la validation de chaque phrase des articles. La règle appliquée est d’exclure tout passage non sélectionné. Le corpus produit est une synthèse éditoriale attribuée : ses phrases ne sont jamais présentées comme des citations littérales de Wikipédia ou des sources externes.

L’ancien `AUDIT.md` décrit l’état du 3 novembre avant collecte. Il est conservé comme trace ; le présent dossier décrit la revue du 3 décembre. Le validateur d’origine indique encore que la revue est en attente, car son contrat initial n’a pas été modifié.

L’extension documentaire est intégrée à l’application et les réponses locales ont été contrôlées. Un pilote de 24 photos a depuis été calibré et testé séparément. Sa couverture est de deux propositions correctes sur six photos connues. Dans l’application, Marrakech utilise la sélection explicite du monument. [Guide de test](../../docs/TESTER.md)
