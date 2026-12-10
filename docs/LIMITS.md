# Périmètre et limites de PatrimoTrip AI

Le prototype est un assistant documentaire local pour découvrir des monuments et préparer des promenades extérieures estimées. Il ne réserve pas de visites et ne garantit pas l’identification d’une photographie.

## Couverture documentaire et visuelle

Treize monuments sont disponibles, dont dix à Paris et trois à Marrakech. Les trois sites marocains disposent d’une sélection historique revue avec des questions ouvertes. Leur reconnaissance automatique est disponible dans un banc d’essai DINOv2. Sa couverture est de deux propositions correctes sur six photos connues dans le petit jeu de test. Dans l’application, la reconnaissance automatique couvre Paris et on peut sélectionner directement un monument des deux villes. [Mesure visuelle](../experiments/marrakech/results/visual-pilot-v1/summary.json)

Une citation exacte reproduit le texte du corpus. Sa pertinence et sa portée historique se vérifient à partir des sources liées aux synthèses éditoriales. Le contrôle initial sur la coexistence des salles de la Koutoubia aboutissait à une abstention. La version de remise restitue la coexistence matérielle tout en conservant la réserve sur un éventuel usage simultané. La réponse sur l’origine de Ben Youssef peut rester partielle.

Les coordonnées indiquent des positions de monuments, pas des entrées visiteurs vérifiées. Les distances sont à vol d’oiseau avec un facteur d’estimation, sans réseau de rues. Les durées de visite sont des hypothèses choisies. Horaires, tarifs et disponibilités doivent être vérifiés auprès des sites concernés.

## Validation des actions et accès

L’application écoute sur la boucle locale et contrôle les requêtes d’écriture HTTP. Les capacités d’approbation MCP sont liées au contenu et à la session, expirent et permettent un traitement idempotent. Ce mécanisme ne constitue pas un contrôle documentaire par groupes. Le périmètre est un utilisateur sur son PC ; l’application n’est pas destinée à être exposée sur Internet dans cette configuration.

Trois injections textuelles synthétiques ont été contrôlées avec le modèle. Les attaques OCR, les documents privés multi-utilisateurs et une campagne d’environ 150 scénarios comparable à l’exemple du professeur ne sont pas couverts. Les outils du modèle restent bornés ; les textes documentaires ne sont jamais des autorisations d’enregistrement.

## Évaluations et entraînement

Les contrôles Marrakech sont un ensemble de développement de 21 questions, avec 17 annotations de passages pertinents. Ils ne sont pas un test indépendant de précision générale. Les jeux de reclassement sont petits, leurs jugements de pertinence sont partiels et les exemples dérivent d’annotations existantes.

L’expérience étendue adapte un reranker sur 864 triplets issus de 18 questions. Les négatifs sont générés automatiquement à partir d’autres monuments et ne sont pas tous relus humainement. Aucune amélioration supplémentaire du modèle adapté n’a été établie. Ce checkpoint expérimental n’est pas le classement utilisé par défaut dans l’application.

Le contrôle photo réel de la livraison porte sur une image déjà vue. Le navigateur utilise aussi des réponses simulées pour isoler les tests d’interface. Ces vérifications doivent rester distinctes des mesures réelles du modèle.

## Matériel et données

La GTX 1650 Ti et les 16 Go de RAM imposent de sérialiser les inférences lourdes. La RAM disponible est descendue sous 1 Go lors des mesures ; les autres programmes influencent cette valeur. L’entraînement est exécuté sur le processeur dans l’environnement présent.

Les fichiers de modèles, rapports et parcours restent locaux. Les références publiques ont été consultées sur Internet pour l’audit et les acquisitions, puis les inférences ont été exécutées localement. Les originaux historiques et l’état antérieur de l’application sont conservés. Aucune publication ni mise à jour GitHub n’a été effectuée.
