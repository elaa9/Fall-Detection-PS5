# Plan — Fall Detection & Tracking

Module : Visual Tracking & Intelligent Applications · 2026–2027
Étudiants : Elaa Hmida, Omar Hmida · Polytechnique de Sousse

---

## 1. Analyse du sujet (job description)

**Besoin** : à partir d'une vidéo / flux caméra, détecter une personne, la suivre, analyser sa posture et lever une alerte en cas de chute potentielle.

**Livrables implicites**
1. Pipeline CV complet : détection → suivi → pose → analyse du mouvement → décision → alerte
2. Jeu de données annoté (public + perso)
3. Interface de démonstration (Streamlit)
4. Évaluation chiffrée (précision, rappel, fausses alertes, latence)

**Rôles proposés**
| Rôle | Responsabilités |
|---|---|
| Data scientist | dataset, annotation, features, seuils, métriques, analyse d'erreurs |
| AI engineer | pipeline temps réel, intégration YOLO/ByteTrack/MediaPipe, Streamlit, packaging |

**Points forts du deck actuel** : fil logique clair (contexte → problématique → pipeline → état de l'art → choix → archi → données → conclusion), conclusion de l'étude comparative bien amenée (« détection ou suivi seuls ne suffisent pas »).

**Faiblesses à corriger avant la soutenance**
- Pas de **définition opérationnelle d'une chute** (quelles règles/seuils ?) → ajouter 1 slide.
- Pas de **métriques d'évaluation** annoncées (Recall, Precision, F1, faux positifs/h, latence).
- Slide « Fonctionnalités » et slide « Architecture » **redondantes** (même pipeline à 7 étapes) → fusionner ou différencier (fonctionnel vs technique).
- Dernier slide : la pile « Détection / Suivi / Estimation / Analyse » est incohérente (« DÉTECTION — identification des chutes », « ANALYSE — alerte et aide déclenchées »). Corriger les libellés.
- Typo : « Entrèe vidéo » (accent grave) sur le slide architecture.
- Aucune slide **risques / limites / éthique** (vie privée, caméra chez des personnes âgées, RGPD).
- Pas de **démo** ni de captures du prototype.
- Slides 3/4 : la ligne YOLO « Haute précision » est mal placée dans l'extraction, vérifier l'alignement du tableau.

---

## 2. Structure de la présentation (≈ 12–15 min + 5 min Q&R)

| # | Slide | Durée | Message clé |
|---|---|---|---|
| 1 | Titre | 0:30 | Sujet, module, équipe |
| 2 | Contexte & motivation | 1:00 | Les chutes = risque majeur chez les seniors ; la détection précoce sauve ; la vision est non intrusive |
| 3 | Problématique & objectifs | 1:00 | Question centrale + 5 objectifs |
| 4 | Fonctionnalités / pipeline conceptuel | 1:30 | Vue d'ensemble en 7 blocs |
| 5 | Étude des solutions existantes | 2:00 | YOLO, ByteTrack, MediaPipe : complémentaires, aucun ne suffit seul |
| 6 | Sélection des modèles & technologies | 1:30 | Choix justifiés, encore en évaluation |
| 7 | Architecture & flux de traitement | 1:30 | Flux de données, entrée → alerte |
| 8 | **(À AJOUTER)** Logique de détection de chute | 1:30 | Règles : chute rapide + posture couchée + immobilité |
| 9 | Construction du jeu de données | 1:30 | UP-Fall, Le2i + 40–50 vidéos perso, annotation |
| 10 | **(À AJOUTER)** Évaluation & métriques | 1:00 | Recall, precision, F1, faux positifs, latence |
| 11 | **(À AJOUTER)** Démo (live ou vidéo de secours) | 2:00 | Prototype Streamlit |
| 12 | Conclusion & prochaines étapes | 1:00 | Roadmap + limites |

---

## 3. Notes orales par slide

### Slide 1 — Titre
« Nous présentons Fall Detection & Tracking, un système intelligent de détection et de suivi des chutes par vision par ordinateur. »

### Slide 2 — Contexte & motivation
- Les chutes sont une cause majeure de blessures graves chez les personnes âgées.
- Le temps entre la chute et la prise en charge est déterminant (le « long lie » aggrave le pronostic).
- Alternatives : capteurs portables (oubliés, non portés) vs caméra (passive, aucune action de l'utilisateur).
- Sujet cohérent avec le module : suivi visuel + application intelligente.

### Slide 3 — Problématique & objectifs
- Question : *comment suivre une personne, analyser ses mouvements et détecter automatiquement une chute potentielle depuis une vidéo ?*
- Les 5 objectifs correspondent aux 5 étapes du pipeline : détecter, suivre, analyser la posture, détecter la chute, alerter.

### Slide 4 — Fonctionnalités proposées
- Parcours des 7 blocs : vidéo → détection → suivi → pose → décision → alerte → interface.
- Insister sur le **temps réel** et sur le **maintien d'identité** (suivi) pour éviter de mélanger plusieurs personnes.

### Slide 5 — Étude des solutions existantes
- **YOLO** : détecte vite et bien, mais image par image, sans mémoire ni posture.
- **ByteTrack** : associe les détections dans le temps (y compris celles à faible score → robuste aux occlusions), mais ne comprend pas la posture.
- **MediaPipe Pose Landmarker** : 33 points clés, précis, mais nécessite une personne déjà localisée.
- Conclusion : il faut les **combiner**.

### Slide 6 — Modèles et technologies
- Détection : YOLO (version Ultralytics, classe `person`).
- Suivi : ByteTrack (intégré à Ultralytics).
- Pose : MediaPipe Pose Landmarker.
- Analyse : Python, NumPy, OpenCV. UI : Streamlit.
- Honnêteté : « choix en cours d'évaluation » → comparer YOLO-Pose seul vs YOLO + MediaPipe (vitesse vs précision).

### Slide 7 — Architecture
- Flux linéaire, chaque bloc a une entrée/sortie claire (boîtes → ID de suivi → 33 landmarks → features → décision → alerte).
- Mentionner la stratégie de latence : MediaPipe appliqué uniquement sur la **boîte de chaque personne suivie** (crop), pas sur l'image entière.

### Slide 8 — Logique de détection (à créer)
Features par personne suivie, calculées sur une fenêtre glissante (~1–2 s) :
- **Ratio largeur/hauteur** de la boîte (> ~1.2 → corps horizontal)
- **Angle du tronc** par rapport à la verticale (épaules → hanches, > ~60°)
- **Vitesse verticale du centroïde** (chute rapide : déplacement > ~0.3 × hauteur en < 1 s)
- **Immobilité après l'impact** (≥ ~1–2 s en position couchée)

Règle : *chute rapide* ET *position couchée* ET *maintenue* → alerte.
Évolution possible : classifieur (Random Forest / LSTM) sur les séquences de landmarks une fois le dataset prêt.

### Slide 9 — Jeu de données
- Public : UP-Fall, Le2i (références en détection de chutes).
- Perso : 40–50 vidéos (chutes simulées + marche, assis, debout, se baisser, s'allonger volontairement).
- Variabilité : angles de caméra, éclairage, distance.
- Annotation : début et fin de chaque chute (outil conseillé : CVAT ou fichier CSV `video, t_start, t_end, label`).
- Split par **vidéo/personne** (pas par frame) pour éviter la fuite de données.
- Préciser : collecte en cours.

### Slide 10 — Évaluation (à créer)
- Niveau événement : un événement prédit est correct s'il chevauche la fenêtre annotée.
- Métriques : Recall (ne rien rater), Precision, F1, **faux positifs par heure**, **délai de détection**, FPS.
- Cas difficiles à tester : s'asseoir brusquement, se pencher, ramasser un objet, s'allonger sur un canapé, occlusion par un meuble.

### Slide 11 — Démo
Voir §6. Prévoir une **vidéo de secours** enregistrée.

### Slide 12 — Conclusion
- Approche complète : détection + suivi + pose + analyse.
- Prochaines étapes : collecte/annotation → implémentation → tests → analyse des fausses alertes → validation sur vidéos inédites.
- Limites assumées + piste éthique (voir §7).

---

## 4. Architecture technique détaillée

```
Vidéo / webcam
   │  cv2.VideoCapture
   ▼
YOLO (classe person) ──► ByteTrack ──► track_id + bbox
                                          │
                                          ▼
                          crop(bbox) ──► MediaPipe Pose (33 landmarks)
                                          │
                                          ▼
              Features : aspect ratio · angle du tronc · vitesse verticale
                                          │
                                          ▼
              Machine à états : NORMAL → CANDIDAT → CHUTE CONFIRMÉE
                                          │
                                          ▼
                       Alerte (UI, log, notification — email/webhook/n8n)
```

**Machine à états (par ID de suivi)**
- `NORMAL` → `CANDIDAT` : chute rapide détectée ET position couchée
- `CANDIDAT` → `CHUTE` : position couchée maintenue ≥ `confirm_s`
- `CANDIDAT` → `NORMAL` : la personne se relève avant `confirm_s`
- Anti-spam : un cooldown évite d'émettre plusieurs alertes pour la même chute.

**Paramètres à calibrer sur le dataset** : `aspect_thr`, `angle_thr`, `drop_thr`, `confirm_s`, `stride` (1 frame sur N).

---

## 5. Plan de réalisation (roadmap)

| Sem. | Tâche | Responsable | Livrable |
|---|---|---|---|
| 1 | Télécharger UP-Fall + Le2i, explorer | Data | notebook d'EDA |
| 1–2 | Enregistrer 40–50 vidéos perso | Les deux | dossier `videos/` |
| 2 | Annoter (CSV début/fin) | Data | `annotations.csv` |
| 2 | Pipeline YOLO + ByteTrack | AI eng. | script de tracking |
| 3 | Ajout MediaPipe + features | AI eng. | module `features.py` |
| 3 | Règles + machine à états | Les deux | `detector.py` |
| 4 | Évaluation + calibration des seuils | Data | tableau de métriques |
| 4 | Analyse des faux positifs | Data | rapport d'erreurs |
| 5 | UI Streamlit + alertes | AI eng. | app finale |
| 5 | Validation sur vidéos inédites + répétition | Les deux | soutenance |

---

## 6. Démo — script de présentation

Dossier : `fall_demo/` (voir `app.py`).

```bash
cd fall_demo
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**Déroulé (≈ 2 min)**
1. Uploader une vidéo courte de marche normale → aucune alerte.
2. Uploader une vidéo avec chute simulée → l'ID suivi passe en `CANDIDAT` puis `CHUTE`, bandeau rouge + entrée dans le journal.
3. Montrer la boîte, l'ID ByteTrack, le squelette MediaPipe et les valeurs (ratio, angle, vitesse).
4. Modifier un seuil dans la barre latérale pour expliquer la calibration.

**Plan B** : vidéo de la démo pré-enregistrée en cas de souci technique.

---

## 7. Risques, limites et éthique

| Risque | Mitigation |
|---|---|
| Faux positifs (s'asseoir vite, s'allonger) | Condition d'immobilité + calibration + analyse d'erreurs |
| Occlusions (meubles) | ByteTrack + tolérance à la perte de pose |
| Faible luminosité | Variations d'éclairage dans le dataset |
| Latence | Stride, crop avant pose, modèle YOLO nano/small |
| Plusieurs personnes | Décision par ID de suivi |
| Vie privée | Traitement local, pas de stockage vidéo par défaut, flouter / ne transmettre que les squelettes, consentement, RGPD |
| Jeu de données perso limité | Compléter par UP-Fall / Le2i, mentionner la limite de généralisation |

---

## 8. Questions probables du jury (et réponses courtes)

1. **Pourquoi ne pas utiliser seulement YOLO-Pose ?** Option à comparer ; MediaPipe donne 33 points plus fins (utile pour l'angle du tronc), YOLO-Pose est plus rapide. Choix en évaluation.
2. **Comment distinguer une chute d'une personne qui s'allonge ?** Vitesse de descente + condition de transition rapide, pas seulement la posture finale.
3. **Quelle est la différence entre détection et suivi ?** Détection = où, image par image. Suivi = qui, dans le temps (ID persistant).
4. **Pourquoi ByteTrack ?** Utilise aussi les détections à faible score → meilleure robustesse aux occlusions ; simple et rapide.
5. **Comment évaluez-vous ?** Métriques au niveau événement + faux positifs/heure + délai de détection + FPS.
6. **Et si la caméra bouge ou l'angle change ?** Les features normalisées (ratios, angle) aident ; l'angle de caméra est une variable du dataset.
7. **Temps réel ?** Cible ≥ 15 FPS sur CPU/GPU modeste avec stride et crops.
8. **Pourquoi des règles et pas du deep learning ?** Baseline interprétable et sans gros dataset ; évolution vers classifieur de séquences (LSTM/RF) quand les données sont prêtes.
9. **Vie privée ?** Traitement local, pas de stockage, seulement les alertes sont émises.

---

## 9. Checklist avant la soutenance

- [ ] Corriger les libellés du dernier slide + typo « Entrée »
- [ ] Ajouter slides : logique de détection, évaluation, démo
- [ ] Fusionner / différencier slides 4 et 7
- [ ] Capture d'écran du prototype dans le deck
- [ ] Vidéo de secours de la démo
- [ ] Chiffres de dataset à jour (nombre de vidéos, durée, nb de chutes)
- [ ] Répartition de la parole entre Elaa et Omar
- [ ] Répétition chronométrée (≤ 15 min)

---

## 10. Références à citer

- Ultralytics YOLO — https://docs.ultralytics.com
- ByteTrack (Zhang et al., ECCV 2022) — *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*
- MediaPipe Pose Landmarker — https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- UP-Fall Detection Dataset (Martínez-Villaseñor et al., 2019)
- Le2i Fall Detection Dataset (Charfi et al.)
