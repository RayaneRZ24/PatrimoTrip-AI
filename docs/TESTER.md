# Tester PatrimoTrip AI sur ton PC

Depuis le dossier `PatrimoTripAI`, lance cette commande dans PowerShell. Garde la fenêtre ouverte pendant tes essais.

```powershell
python hybrid-v1/app_local.py --open
```

L’application s’ouvre à `http://127.0.0.1:8765`. Si une instance précédente est ouverte, arrête-la avec `Ctrl+C` dans sa fenêtre avant de relancer. En quittant, `Ctrl+C` arrête le serveur local.

## Vérifier l’application

| Essai | Ce que tu fais | Ce que tu dois observer |
|---|---|---|
| Photo de la Bahia | Dans **Explorer une photo**, coche **Je connais le monument**, sélectionne **Palais El Bahia** sous **Marrakech**, charge [b-t2.jpg](../morocco-marrakech-v1/visual-pilot-v1/images/b-t2.jpg) et demande « Quel architecte a travaillé sur les agrandissements commandés par Ba Ahmed ? » | L’écran indique **Identité fournie par vous**. La réponse distingue l’architecte El Mekki du commanditaire Ba Ahmed et du noyau ancien de Si Moussa. Dans **Sources citées**, ouvre `[S1]` pour retrouver les références, puis télécharge la fiche PDF. |
| Incertitude | Dans **Poser une question**, choisis **Médersa Ben Youssef** et demande « Combien de chambres et quelle capacité d’accueil avait Ben Youssef ? » | La réponse sourcée indique que les décomptes divergent. |
| Contexte manquant | Dans le même onglet, choisis **Reconnaître le nom écrit dans ma question** et saisis « Qui a construit ce monument ? » | L’assistant demande quel monument tu veux étudier. **Choisir un monument** ramène au sélecteur. Les boutons de fiche monument apparaissent après une analyse associée à un monument. |
| Parcours | Dans **Composer un parcours**, choisis **Palais El Bahia** et garde quatre heures, quatre étapes maximum et trente minutes par monument. | Les trois étapes proposées sont à Marrakech. Les temps sont des estimations. Clique sur **Confirmer et enregistrer** si tu veux créer un parcours de test, puis vérifie qu’il apparaît dans les parcours et que l’export JSON s’ouvre. |
| Reconnaissance parisienne | Dans **Explorer une photo**, sélectionne **Proposer un monument à Paris** et charge [la photo de contrôle de la tour Eiffel](../hybrid-v1/evaluation-v1/images/a01.jpg) avec la question « Pourquoi cet édifice a-t-il été construit ? » | La tour Eiffel est proposée et la réponse cite une source. Ce contrôle peut prendre plus d’une minute. |

La vérification dans Edge a utilisé Qwen sur la photo de la Bahia et a aussi contrôlé la citation, le PDF, la clarification et les étapes du parcours. [Résultat de la vérification](../experiments/marrakech/results/recette-browser-v2/summary.json)

## Essayer la reconnaissance expérimentale de Marrakech

La [galerie de contrôle](../morocco-marrakech-v1/visual-pilot-v1/index.html) te permet d’ouvrir les 24 JPEG et de voir leur source, leur licence et leur groupe. Les résultats utilisent neuf références, six photos de calibration et neuf photos de test. Dans le test, le système propose deux identités exactes sur six photos de monuments connus et s’abstient sur les quatre autres. Il s’abstient aussi sur les trois photos hors catalogue. Les deux photos de la Bahia du test ont obtenu une abstention. C’est pour cette couverture limitée que la reconnaissance automatique de Marrakech reste dans l’expérience. [Résultats par photo](../experiments/marrakech/results/visual-pilot-v1/heldout-results.json)

Pour comparer directement une photo avec les seuils du pilote, ouvre une deuxième fenêtre PowerShell dans le dossier du projet et exécute cette commande. Le JPEG `k-t2.jpg` donne une proposition Koutoubia et `b-t2.jpg` donne une abstention. Tu peux remplacer le dernier chemin par ton propre JPEG ou PNG.

```powershell
python experiments/marrakech/evaluate_visual_pilot.py --run experiments/marrakech/results/visual-pilot-v1 --image morocco-marrakech-v1/visual-pilot-v1/images/k-t2.jpg
```

Pour recalculer les seuils sur le jeu fixé et refaire le test dans un nouveau dossier de résultats, exécute la commande sans `--image`.

```powershell
python experiments/marrakech/evaluate_visual_pilot.py --run experiments/marrakech/results/visuel-mon-controle
```

Les scores de similarité servent à comparer les images. La présence d’une bonne proposition sur ce petit jeu ne donne pas une estimation fiable de la précision pour d’autres photos. Deux monuments hors catalogue apparaissent dans les deux groupes, avec des images et photographes distincts. [Protocole et mesures](../experiments/marrakech/results/visual-pilot-v1/summary.json)

## Vérifier les annotations du reranker

Cette commande revérifie que chaque passage correspond au document figé, que les 864 triplets sont distincts et que les groupes de monuments et de documents sont séparés.

```powershell
python experiments/reranker/audit_annotations.py
```

J’ai relu les 30 questions avec leur preuve positive et 36 paires négatives. Parmi les preuves positives, le passage `Q193193-2` établit le vitrage de la Sainte-Chapelle et le titre permet d’identifier le lieu. L’explication liée aux reliques figure dans un autre passage. Les 828 autres paires négatives ont un contrôle de provenance et de structure. Une relecture sémantique individuelle reste à faire sur ces paires. [Notes de relecture](../experiments/reranker/annotation_review.json) · [Exemples et sources vérifiables](../experiments/reranker/results/expanded-v2/annotation-audit.json)

Le résultat de l’adaptation demeure le même sur Marrakech. Le reranker initial et le reranker adapté obtiennent tous deux un nDCG@5 de 0,962 sur les 17 questions annotées du pilote. Le score observé sert à la comparaison sur ce jeu de contrôle. [Résultats des trois méthodes](../experiments/reranker/results/expanded-v2/marrakech-transfer.json)

Si tu veux revenir sur une réponse, relève la question, le nom ou le fichier de la photo et la citation affichée. Pour un échec technique, télécharge le ZIP depuis **Diagnostic technique** dans le résultat.
