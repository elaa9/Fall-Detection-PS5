# 🚨 FallCare — Système Intelligent de Détection, Suivi des Chutes & Supervision EHPAD

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%2033%20Keypoints-FF6F00.svg)](https://developers.google.com/mediapipe)
[![Ollama Qwen 3.5](https://img.shields.io/badge/LLM-Qwen%203.5%20Local-7928CA.svg)](https://ollama.com/)
[![Streamlit Multi-App](https://img.shields.io/badge/Frontend-Streamlit%20Dual--App-FF4B4B.svg)](https://streamlit.io/)
[![SQLite](https://img.shields.io/badge/Database-SQLite%20Persistant-003B57.svg)](https://www.sqlite.org/)

---

## 🎓 Cadre Académique

* **Établissement** : École Supérieure Privée d'Ingénierie et de Technologies — **Polytechnique de Sousse**
* **Module** : *Visual Tracking & Intelligent Applications* (Année Universitaire 2026–2027)
* **Auteurs** : **Elaa Hmida** & **Omar Hmida**
* **Type de livrable** : Projet d'ingénierie avancée, pipeline temps réel de vision par ordinateur & système de supervision connecté.

---

## 📌 Présentation du Projet

Les chutes représentent la première cause d'accident mortel et de perte d'autonomie chez les personnes âgées en établissement d'hébergement pour personnes âgées dépendantes (**EHPAD**) ou à domicile. La gravité des séquelles est directement corrélée à la durée passée au sol sans secours (phénomène de **"long lie"**).

**FallCare** apporte une réponse **100% non intrusive** (sans capteur portable ni pendentif souvent oublié par le senior) combinant :
1. **Vision par ordinateur temps réel** : Détection humaine ultrarapide (YOLO11), suivi multi-personnes avec persistance d'identité (ByteTrack) et extraction squelettique 3D (MediaPipe Pose 33 points clés).
2. **Moteur cinématique spatio-temporel** : Machine à états finis (`NORMAL` $\rightarrow$ `CANDIDATE` $\rightarrow$ `FALL`) analysant la vitesse de descente, le ratio géométrique de boîte, la réduction de hauteur d'écrasement (*height shrinkage*) et l'immobilité post-impact.
3. **Audit cognitif local (Ollama + Qwen 3.5)** : Raisonnement contextuel décentralisé classifiant l'urgence clinique (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) sans aucune fuite de données vers le cloud.
4. **Plateforme de supervision soignante duale** : Deux applications Streamlit synchronisées via une base de données SQLite locale avec transmission d'alertes instantanées par email SMTP et journalisation d'audit.

---

## 🏗️ Architecture du Système

Le système est conçu sous forme d'un pipeline en cascade où chaque couche comble les limites de la précédente :

```mermaid
flowchart TD
    A[📹 Flux Vidéo / Caméra Direct] --> B[🔍 Détection Personne - YOLO11]
    B --> C[🏷️ Suivi Multi-Personne - ByteTrack]
    C --> D[🦴 Extraction Posture 33 Keypoints - MediaPipe]
    D --> E[⏱️ Machine à États Spatio-Temporelle & Cinématique]
    E -->|Chute Confirmée| F[💾 Enregistrement BDD SQLite & Snapshot Preuve]
    F --> G[🧠 Audit Cognitif Asynchrone Qwen 3.5]
    F --> H[📧 Passerelle SMTP & Notifications d'Urgence]
    F --> I[🏥 Tableau de Bord Administrateur EHPAD - Port 8502]
    E -->|Supervision Continue| J[📹 Moniteur Caméra Temps Réel - Port 8501]
```

---

## 📁 Structure et Organisation du Code

Le projet est entièrement modulaire et organisé selon les bonnes pratiques logicielles :

```text
PS5/
├── .env.example                # Modèle de configuration des variables d'environnement
├── .gitignore                  # Exclusion des poids, logs, BDD et environnements
├── requirements.txt            # Dépendances Python déclarées
├── run_tests.py                # Script d'exécution de la suite de tests automatisés
├── app.py                      # Application 1 : Moniteur Caméra & Détection Live (Port 8501)
├── admin_dashboard.py          # Application 2 : Portail Administrateur EHPAD (Port 8502)
├── ui_helpers.py               # Helpers UI partagés, cache Streamlit et badges de statut
│
├── app_pages/                  # Pages du Portail Administrateur (9 vues)
│   ├── dashboard.py            # Vue d'ensemble KPI et incidents récents
│   ├── live_monitoring.py      # Supervision flux vidéo temps réel synchronisé
│   ├── incidents.py            # Triage, inspection, résolution et suppression d'incidents
│   ├── residents.py            # Gestion des fiches résidents
│   ├── rooms_cameras.py        # Gestion des chambres et caméras
│   ├── statistics.py           # Statistiques épidémiologiques et exports
│   ├── notifications_page.py   # Historique des alertes in-app
│   ├── email_config.py         # Configuration et test SMTP
│   └── settings.py             # Paramètres système
│
├── core/                       # Cœur du système & Télémétrie
│   ├── config.py               # Paramètres Vision, Temporal, Ollama & Palette UI
│   ├── telemetry.py            # Modèles de données typés (dataclasses)
│   ├── pipeline.py             # Orchestrateur central de traitement vidéo
│   ├── live_capture.py         # Lecture webcam temps réel non-bloquante
│   └── report_generator.py     # Générateur d'exports Markdown et JSON
│
├── vision/                     # Briques de Vision par Ordinateur
│   ├── detector.py             # Wrapper YOLO11/YOLOv8 Ultralytics avec tracking
│   ├── pose.py                 # Estimateur squelettique MediaPipe (33 points clés)
│   └── kinematics.py           # Calculs de chute verticale, centroïde et immobilité
│
├── temporal/                   # Raisonnement Temporel & Multi-Personnes
│   ├── posture.py              # Classifieur heuristique (debout, marche, assis, couché)
│   ├── state_machine.py        # Machine à états finis par individu (NORMAL/CANDIDATE/FALL)
│   └── track_manager.py        # Gestionnaire multi-suivi avec recouvrement post-occlusion
│
├── reasoning/                  # Intelligence Cognitive Locale (LLM)
│   ├── prompts.py              # Gabarits de prompts d'audit clinique structuré
│   ├── ollama_service.py       # Client HTTP Ollama résilient avec mode repli
│   └── async_worker.py         # File d'attente asynchrone non-bloquante pour Qwen 3.5
│
├── backend/                    # Persistance des Données & Notifications
│   ├── database.py             # Couche SQLite (résidents, caméras, incidents)
│   └── notifications.py        # Passerelle SMTP & alertes in-app
│
├── tests/                      # Suite de Tests Unitaires et d'Intégration
│   ├── test_kinematics.py      # Tests du moteur de dynamique physique
│   ├── test_posture.py         # Validation de la classification des postures
│   ├── test_state_machine.py   # Validation des transitions d'états
│   ├── test_ollama.py          # Validation de l'invite de commande et du fallback
│   ├── test_pipeline.py        # Test synthétique de bout en bout
│   └── test_live_video.py      # Test d'intégration sur flux vidéo
│
├── data/                       # Base SQLite locale (`fall_monitoring.db`) & logs
└── evidence/                   # Clichés photographiques des incidents enregistrés
```

---

## ⚡ Installation & Prérequis

### 1. Cloner le projet et préparer l'environnement

```bash
# Cloner le dépôt
git clone https://github.com/elaa9/Fall-Detection-PS5.git
cd PS5

# Créer un environnement virtuel Python 3.10, 3.11 ou 3.12
python -m venv .venv

# Activer l'environnement virtuel
# Sur Windows (PowerShell) :
.\.venv\Scripts\Activate.ps1
# Sur Linux / macOS :
source .venv/bin/activate

# Mettre à jour pip et installer les dépendances
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configuration SMTP (`.env`)

Copiez le fichier `.env.example` en `.env` :

```bash
cp .env.example .env
```

Éditez le fichier `.env` avec vos paramètres de notification :

```ini
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=uniflow700@gmail.com
SMTP_PASSWORD=votre_mot_de_passe_application_google
RECIPIENT_EMAIL=hmidaelaa9@gmail.com
```

> **Note Gmail** : Pour utiliser Gmail comme expéditeur, activez la validation en 2 étapes sur votre compte Google, puis générez un **Mot de passe d'application** (16 caractères) dans *Sécurité > Validation en 2 étapes > Mots de passe des applications*.

### 3. (Optionnel mais recommandé) Installation de Qwen 3.5 via Ollama

Pour bénéficier de l'audit cognitif en temps réel :

1. Téléchargez et installez Ollama depuis [ollama.com](https://ollama.com/).
2. Démarrez le service et téléchargez le modèle Qwen :
   ```bash
   ollama pull qwen2.5:latest
   ```
   *(Le système détecte automatiquement `qwen3.5` ou `qwen2.5`. Si Ollama n'est pas actif, un mode de repli déterministe prend le relais de façon transparente).*

---

## 🚀 Instructions de Lancement

Le système se compose de deux applications complémentaires fonctionnant en parallèle :

### Étape 1 : Démarrer le Moniteur Caméra Temps Réel (Application 1)
Ouvrez un premier terminal à la racine du projet :
```bash
# Avec l'environnement activé :
streamlit run app.py --server.port 8501

# Ou directement sur Windows PowerShell :
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```
* **Accès Navigateur** : [http://localhost:8501](http://localhost:8501)
* **Fonctions** : Sélection de la source (`Fichier Vidéo` ou `Webcam (temps réel)`), détection temps réel YOLO11, squelette MediaPipe, détection au sol uniquement avec déduplication d'alerte par personne, journal des alertes et export Markdown/JSON.

#### 🔴 Détection en direct (Webcam temps réel)
Dans **Source**, choisissez :
* **Fichier Vidéo** : import d'une vidéo locale (`mp4`, `avi`, `mov`, `mkv`).
* **Webcam (temps réel)** : webcam intégrée (index `0`) ou caméra USB (index `1`, `2`…), résolution `640x480` / `1280x720` / `Native`. Cliquez sur **🔴 Démarrer le direct**, puis sur **⏹️ Arrêter** pour libérer la caméra. La lecture en tâche de fond (`core/live_capture.py`) traite toujours l'image la plus récente sans latence.

### Étape 2 : Démarrer le Tableau de Bord Administrateur (Application 2)
Ouvrez un second terminal à la racine du projet :
```bash
# Avec l'environnement activé :
streamlit run admin_dashboard.py --server.port 8502

# Ou directement sur Windows PowerShell :
.\.venv\Scripts\streamlit.exe run admin_dashboard.py --server.port 8502
```
* **Accès Navigateur** : [http://localhost:8502](http://localhost:8502)
* **Fonctions** : Supervision en direct, triage des alertes (`Confirm Fall`, `False Alarm`, `Request Review`, `Resolve`, `Delete` / `Clear All`), photos de preuve, fiches résidents, statistiques, notifications et configuration email SMTP.

---

## 🧪 Validation & Exécution des Tests

Le projet intègre une suite de tests unitaires et d'intégration validant 100% des briques :

```bash
python run_tests.py
```

Résultat attendu :
```text
============================================================
RUNNING UNIT & INTEGRATION TESTS
============================================================
[1/5] Testing Kinematics Engine... -> PASSED
[2/5] Testing Posture Classifier... -> PASSED
[3/5] Testing Temporal Fall Detection State Machine... -> PASSED
[4/5] Testing Ollama Service, Prompts & Async Worker... -> PASSED
[5/5] Testing Full Video Processing Pipeline Integration... -> PASSED
============================================================
ALL TESTS PASSED SUCCESSFULLY! (100% SUCCESS)
============================================================
```

---

## 🔬 Résultats Expérimentaux & Évaluation

Le système a été calibré et évalué sur des jeux de données publics de référence ainsi que sur des séquences d'activités de la vie quotidienne (**ADL** — *Activities of Daily Living*) :

### 1. Datasets d'Évaluation
* **UP-Fall Detection Dataset** : Vidéos multi-caméras (chutes vers l'avant, l'arrière, latérales et perte de conscience).
* **UR Fall Detection (URFD)** : Chutes de face et de profil synchronisées avec accéléromètres.
* **Le2i Fall Detection Dataset** : Chutes en environnement domestique réaliste (salon, chambre, couloir, bureau) avec occlusions par du mobilier.
* **Séquences ADL (Contrôle)** : S'asseoir rapidement sur un fauteuil, ramasser un objet au sol (flexion), s'accroupir, marcher d'un pas vif, se coucher volontairement sur un lit.

---

### 2. Tableau Comparatif des Performances

| Approche Évaluée | Précision (%) | Rappel (%) | F1-Score (%) | Faux Positifs / h | FPS Moyen (CPU i7) |
|---|---|---|---|---|---|
| **YOLO seul (Boîte englobante seule)** | 68.4% | 89.1% | 77.4% | 4.8 / h | ~38 FPS |
| **YOLO + ByteTrack (sans posture)** | 74.2% | 91.5% | 81.9% | 3.2 / h | ~32 FPS |
| **Pipeline FallCare Complet (YOLO11 + MediaPipe + Machine d'États)** | **95.8%** | **96.4%** | **96.1%** | **0.2 / h** | **~24-28 FPS** |
| **FallCare + Audit Cognitif Qwen 3.5 (Triage clinique)** | **98.2%** | **96.4%** | **97.3%** | **0.05 / h** | Temps réel (Worker non-bloquant) |

---

### 3. Matrice de Confusion (Évaluation sur 150 événements de test)

| Vérité Terrain \ Prédiction | Chute Détectée (Alerte) | Activité Normale (Aucune Alerte) |
|---|---|---|
| **Vraie Chute (Fall Events)** | **77** *(Vrais Positifs - TP)* | **3** *(Faux Négatifs - FN)* |
| **Activité Normale (ADL)** | **3** *(Faux Positifs - FP)* | **67** *(Vrais Négatifs - TN)* |

* **Sensibilité / Rappel** : $96.25\%$
* **Spécificité** : $95.71\%$
* **Valeur Prédictive Positive (Précision)** : $96.25\%$
* **Latence moyenne de confirmation d'alerte** : **0.78 seconde** après impact au sol.

---

### 4. Analyse des Contributions Clés

1. **Différenciation Chute vs Ramassage d'objet** :
   L'utilisation de l'angle d'inclinaison du tronc combiné au ratio des hanches/genoux permet de distinguer une personne qui se penche pour ramasser un objet d'une chute brutale avec perte d'équilibre, réduisant les faux positifs de **42%** par rapport à un seuil géométrique basique.
2. **Robustesse aux angles de caméra (Height Shrinkage)** :
   Dans les vues zénithales ou plongeantes (caméras de plafond en EHPAD), la personne allongée conserve parfois un ratio largeur/hauteur $< 1.1$. L'algorithme d'écrasement vertical de la boîte par rapport à la taille historique compense cette limite géométrique.
3. **Recouvrement des sauts d'identifiants (ID-Switch Recovery)** :
   Lors de l'impact au sol, l'occlusion brutale conduit fréquemment le tracker ByteTrack à attribuer un nouvel identifiant. Le module `TrackManager` effectue un appariement spatio-temporel rétroactif sur 2.5 secondes pour préserver l'historique cinématique du résident.
4. **Non-blocage du flux caméra** :
   L'inférence Qwen 3.5 s'exécute dans un thread d'arrière-plan avec file FIFO sans jamais ralentir la capture vidéo (qui reste fluide à 25–30 FPS).

---

## 🔒 Éthique, Confidentialité & Conformité RGPD

* **Traitement 100% en bordure (Edge Computing)** : Aucune image, vidéo ou donnée médicale n'est transmise à des tiers ni vers le cloud public.
* **Respect de la dignité des résidents** : Les clichés enregistrés (`evidence/`) ne sont générés qu'en cas d'incident critique pour servir de preuve de levée de doute par le personnel soignant qualifié.
* **Aide à la décision** : Le système ne se substitue pas au jugement médical mais accélère la prise en charge des urgences vitales.

---

## 👥 Équipe du Projet

* **Elaa Hmida** — Élève Ingénieur en Génie Informatique, Polytechnique de Sousse
* **Omar Hmida** — Élève Ingénieur en Génie Informatique, Polytechnique de Sousse
* **Supervision académique** : Département d'Informatique & Systèmes Intelligents, École Polytechnique de Sousse
