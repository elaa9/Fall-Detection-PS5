# Contexte de la présentation — Fall Detection & Tracking

> Document de contexte à réutiliser (briefing pour répétition, ou à coller en début de conversation avec une IA pour préparer la soutenance).

## Qui / quoi / où
- **Équipe** : Elaa Hmida et Omar Hmida
- **Établissement** : École Supérieure Privée des Ingénieurs Polytechnique de Sousse
- **Module** : Visual Tracking & Intelligent Applications
- **Année** : 2026–2027
- **Type de livrable** : soutenance de projet (état d'avancement : phase de conception, collecte de données en cours)
- **Langue** : français (termes techniques en anglais)

## Sujet en une phrase
Système intelligent qui, à partir d'une vidéo ou d'un flux caméra, détecte une personne, la suit dans le temps, analyse sa posture et déclenche une alerte en cas de chute potentielle.

## Problème
Les chutes sont un risque majeur chez les personnes âgées ; l'alerte rapide réduit la gravité. La vision par ordinateur est une solution non intrusive (pas de capteur à porter).

**Question centrale** : comment la vision par ordinateur peut-elle suivre une personne, analyser ses mouvements et détecter automatiquement une chute potentielle à partir d'une vidéo ?

## Approche
Pipeline en cascade, chaque brique comble les limites de la précédente :

| Brique | Outil | Apport | Limite seule |
|---|---|---|---|
| Détection | YOLO | Localise la personne vite et bien | Pas de mémoire, pas de posture |
| Suivi | ByteTrack | ID persistant, robuste aux occlusions | Ne comprend pas la posture |
| Pose | MediaPipe Pose Landmarker | 33 points clés du corps | Besoin d'une personne localisée |
| Analyse | Python, NumPy, OpenCV | Features + règles de décision | — |
| Interface | Streamlit | Résultats et alertes en direct | — |

**Conclusion de l'étude** : la détection ou le suivi seuls ne suffisent pas ; il faut les combiner avec l'analyse de posture.

## Logique de décision (proposée)
Fenêtre glissante par personne suivie :
- ratio largeur/hauteur de la boîte
- angle du tronc (épaules → hanches) par rapport à la verticale
- vitesse verticale du centroïde
- immobilité en position couchée

Chute = descente rapide + position couchée maintenue → alerte. Évolution possible vers un classifieur de séquences (RF/LSTM).

## Données
- Publics : **UP-Fall**, **Le2i**
- Personnels : **40 à 50 vidéos** (chutes simulées + marche, assis, debout)
- Variations : angles de caméra, éclairage
- Annotation : début et fin de chaque chute
- **Statut : collecte en cours, jeu de données non finalisé**

## Statut honnête (à dire à l'oral)
- Choix technologiques **en cours d'évaluation**, pas figés.
- Dataset **en cours de constitution**.
- Un prototype de démonstration basé sur règles existe (`fall_demo/app.py`), pas encore calibré sur le dataset final.
- Aucun chiffre de performance final n'est annoncé tant que l'évaluation n'est pas faite.

## Évaluation prévue
Recall, precision, F1 au niveau événement ; faux positifs par heure ; délai de détection ; FPS. Split par vidéo/personne.

## Prochaines étapes
1. Collecte et annotation du jeu de données
2. Implémentation des modules sélectionnés
3. Tests fonctionnels et évaluation des performances
4. Analyse des fausses alertes
5. Validation sur nouvelles vidéos

## Ton et style attendus
- Académique mais accessible, phrases courtes.
- Insister sur : **combinaison** des briques, **temps réel**, **non intrusif**, **honnêteté sur l'état d'avancement**.
- Éviter : promesses de performance non mesurées, jargon sans définition.

## Glossaire express
- **Détection** : trouver où est la personne dans chaque image.
- **Suivi (tracking)** : garder la même identité d'une image à l'autre.
- **Pose estimation** : repérer les articulations (épaules, hanches, genoux…).
- **Faux positif** : alerte alors qu'il n'y a pas de chute.
- **Rappel (recall)** : part des vraies chutes détectées.
- **Long lie** : temps passé au sol sans secours après une chute.
