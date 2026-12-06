# Évaluation de la détection d’émotions

Les expériences utilisent la même version du prétraitement et les mêmes partitions officielles nettoyées. Le vocabulaire Keras, les embeddings Word2Vec, la longueur maximale de 41 tokens et les poids de classe sont calculés à partir du train. Les négations restent dans les entrées. Les chevauchements de textes normalisés sont retirés avant la vectorisation.

La classe `joy` représente 33,54 % du train et 34,75 % du test. `surprise` représente respectivement 3,54 % et 3,30 %. Conserver ces partitions maintient le jeu de test de référence tout en préservant des proportions proches après nettoyage. La commande de préparation fournit aussi un repartitionnement stratifié pour une expérience séparée.

Le modèle à déployer est choisi sur la validation. La note de sélection donne le même poids au Macro-F1 et à la moyenne des rappels de `anger` et `fear`. Le Macro-F1 représente chaque émotion avec le même poids malgré le déséquilibre. Le rappel des deux classes prioritaires mesure la part des messages à escalader que le système détecte.

- [Classement sur la validation](evaluation/validation.csv)
- [Comparaison sur le test](evaluation/test_summary.csv)
- [Répartition des classes par partition](evaluation/class_distribution.csv)
- [Confusions du modèle retenu](evaluation/selected_confusions.csv)
- [Messages mal classés et scores](evaluation/selected_errors.csv)

Les matrices de confusion comptent les vraies classes en ligne et les prédictions en colonne. Les rapports par classe indiquent la précision, le rappel, le F1 et le nombre de messages de chaque émotion. Les contrôles gelés utilisent le même SimpleRNN et la même initialisation Word2Vec que leurs variantes affinées. Les mesures de temps séparent le préentraînement Word2Vec de l’entraînement du classifieur.

## CBOW LSTM avec SMOTE

SMOTE a porté chaque émotion à 5 340 exemples d’entraînement, pour un total de 32 040. Les voisins sont choisis dans l’espace TF-IDF du train, au sein de la même classe. L’interpolation se fait sur les séquences d’embeddings. Les poids de classe sont désactivés pour cet entraînement. Le tableau mesure les sorties des deux classifieurs sur les mêmes 2 000 messages, avant les règles de triage d’Écho.

| Équilibrage | Accuracy | Macro-F1 | Rappel colère | Rappel peur |
|---|---:|---:|---:|---:|
| Poids de classe | 90,95 % | 86,80 % | 89,82 % | 88,84 % |
| SMOTE | 90,50 % | 87,20 % | 90,91 % | 85,27 % |

Le modèle SMOTE retrouve trois messages de colère supplémentaires et huit messages de peur de moins. Le Macro-F1 augmente de 0,40 point sur le test. Sur la validation, le score de sélection passe de 90,25 % à 89,42 %. Cette comparaison porte sur CBOW LSTM.

- [Effectifs avant et après SMOTE](evaluation_smote/cbow_lstm/training_distribution.csv)
- [Résultats SMOTE sur le test](evaluation_smote/cbow_lstm/test_summary.csv)

## Benchmark historique avec poids de classe

| Modèle | Accuracy | Macro-F1 | Weighted-F1 | Rappel colère | Rappel peur |
|---|---:|---:|---:|---:|---:|
| Keras SimpleRNN | 82,20 % | 73,65 % | 82,32 % | 83,27 % | 79,02 % |
| Keras LSTM | 88,45 % | 84,16 % | 88,83 % | 90,18 % | 82,59 % |
| CBOW SimpleRNN | 86,90 % | 82,13 % | 86,94 % | 85,09 % | 84,82 % |
| **CBOW LSTM · retenu** | **90,95 %** | **86,80 %** | **91,14 %** | **89,82 %** | **88,84 %** |
| Skip-Gram SimpleRNN | 84,05 % | 78,07 % | 84,19 % | 77,82 % | 78,57 % |
| Skip-Gram LSTM | 91,40 % | 87,06 % | 91,51 % | 91,64 % | 83,48 % |
| CBOW SimpleRNN gelé | 20,70 % | 18,96 % | 22,92 % | 12,00 % | 33,93 % |
| Skip-Gram SimpleRNN gelé | 31,70 % | 25,70 % | 34,20 % | 14,18 % | 32,14 % |

- **Keras et Word2Vec**. Les deux LSTM Word2Vec gagnent au moins 2,6 points de Macro-F1 sur Keras LSTM. Côté SimpleRNN, le gain va de 4,4 points avec Skip-Gram à 8,5 avec CBOW.
- **CBOW et Skip-Gram**. CBOW obtient le meilleur Macro-F1 avec SimpleRNN. Avec LSTM, Skip-Gram obtient le meilleur Macro-F1 sur le test, avec un écart de 0,25 point. CBOW LSTM détecte 12 messages de peur de plus sur le même test.
- **SimpleRNN et LSTM**. LSTM gagne de 4,7 à 10,5 points de Macro-F1 selon l’embedding. Les fichiers des modèles affinés passent de 18,38 Mo environ pour SimpleRNN à 18,76 Mo pour LSTM, avec 31 680 paramètres supplémentaires.
- **Fine-tuning**. En gardant le SimpleRNN et la matrice initiale, rendre les embeddings entraînables fait passer le Macro-F1 de 18,96 % à 82,13 % pour CBOW et de 25,70 % à 78,07 % pour Skip-Gram.

**Modèle sélectionné dans ce benchmark.** CBOW LSTM obtient une note de sélection de 90,25 % sur la validation, devant Skip-Gram LSTM à 88,56 %. Il améliore le rappel moyen des classes prioritaires tout en restant proche du meilleur Macro-F1 sur le test. Les deux LSTM Word2Vec ont 1 560 530 paramètres. Leurs entraînements observés durent 172 s pour CBOW et 245 s pour Skip-Gram, hors préentraînement. Les modèles proviennent de sessions et d’environnements Python différents, donc ces temps donnent un ordre de grandeur.

## Erreurs et conséquences métier

- **Joie vers attachement · 48 cas.** Un message étiqueté `joy` évoque le « paradise », des baisers et un « world of love ». Les marques d’affection rendent les deux labels plausibles. Une erreur peut déclencher une invitation ambassadeur à la place d’une demande d’avis.
- **Peur vers surprise · 13 cas.** Le message « i began to feel very strange » exprime une réaction sans préciser la menace. La revue produit risque alors de retarder le soutien au client.
- **Colère vers tristesse · 11 cas.** Un message étiqueté `anger` parle de stress malgré des activités agréables. La colère implicite est facile à manquer. Dans une file client, cette confusion peut déclencher une réponse empathique sans escalade. Le modèle manque 28 messages sur 275 pour `anger` et 25 sur 224 pour `fear`. Suivre les deux rappels séparément permet de voir laquelle des escalades est la plus souvent manquée.

## Courbes d’apprentissage

En fin d’entraînement, Keras SimpleRNN atteint 98,8 % d’accuracy sur le train et 76,8 % sur la validation. Sa loss de validation remonte de 0,573 au meilleur point à 0,835 à la dernière époque. Keras LSTM présente un écart plus faible en fin d’entraînement, avec 98,3 % sur le train et 90,2 % sur la validation. La restauration des poids au minimum de la loss de validation évite d’évaluer les poids de la dernière époque quand la généralisation se dégrade. Ces observations décrivent un entraînement par configuration avec la seed 42. La variabilité entre seeds reste à mesurer.

Les messages d’Emotion sont informels. Une émotion prédite peut guider le tri, mais une évaluation sur des tickets clients annotés reste nécessaire pour mesurer la qualité des escalades dans le contexte métier.
