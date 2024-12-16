# Projet Handball Tracking

## Description
Le projet **Handball Tracking** vise à détecter et suivre des objets dans des vidéos de handball. Les objets ciblés sont les **joueurs**, les **gardiens**, les **arbitres** et le **ballon**. Pour cela, nous avons utilisé plusieurs modèles **YOLO** et intégré des techniques avancées de suivi, comme **ByteTrack**, le **filtre de Kalman**, et une **interpolation limitée**, pour garantir une détection et un suivi robustes, même dans des situations complexes comme des passes rapides ou des occultations.

---

## Structure du Projet

### 1. **Fichier `main.py`**
Le fichier principal de notre projet. Il orchestre l'ensemble du processus :
- Chargement des modèles YOLO distincts pour :
  - Les joueurs, gardiens et arbitres.
  - Le ballon.
- Lecture des frames à partir de la vidéo d'entrée.
- Initialisation des trackers :
  - Un tracker général pour les joueurs, gardiens et arbitres.
  - Un tracker spécifique pour le ballon.
- Gestion des détections et suivi dans les frames.
- Annoter les frames avec des formes visuelles :
  - Ellipses pour les joueurs, gardiens et arbitres.
  - Un triangle pour représenter le ballon.
- Sauvegarde de la vidéo annotée dans un fichier de sortie.

---

### 2. **Fichier `tracker.py`**
Ce fichier gère le suivi des joueurs, gardiens et arbitres à l'aide de ByteTrack.  

#### **Fonctions principales :**
- **`detect_frames`** : Effectue les détections pour un lot de frames en utilisant un modèle YOLO.
- **`get_object_tracks`** :
  - Traite les détections pour les joueurs, gardiens et arbitres.
  - Associe les objets détectés entre les frames en attribuant des IDs cohérents grâce à ByteTrack.
- **`draw_annotations`** : Ajoute des annotations visuelles pour identifier clairement chaque objet dans la vidéo.

---

### 3. **Fichier `ball_track.py`**
Ce fichier est dédié au suivi du ballon et combine plusieurs techniques pour assurer un suivi fluide et précis :
- **ByteTrack** :
  - Associe les détections du ballon entre les frames, en gérant les changements rapides de position.
- **Filtre de Kalman** :
  - Lisse les trajectoires pour réduire le bruit des détections YOLO.
  - Prédit la position du ballon lorsqu'il n'est pas détecté, par exemple en cas d'occultation ou de passes rapides.
- **Interpolation limitée** :
  - Comble les petites lacunes dans les détections (1 à 2 frames manquées) pour garantir une continuité visuelle.

Ce fichier est conçu spécifiquement pour traiter les mouvements rapides et imprévisibles du ballon.

---

### 4. **Fichiers de Utils**
#### **Fichier `utils/video_utils.py`**
Contient des outils pour gérer les vidéos :
- **`read_video`** : Charge les frames d'une vidéo.
- **`save_video`** : Sauvegarde une liste de frames dans une vidéo annotée.

#### **Fichier `utils/bbox_utils.py`**
Fournit des fonctions pour manipuler les boîtes englobantes :
- **`get_center_of_bbox`** : Calcule le centre d'une boîte englobante.
- **`get_bbox_width`** : Retourne la largeur d'une boîte englobante.
- **`get_foot_position`** : Calcule la position des pieds pour des annotations précises.

---

### 5. **Dossier `stubs`**
Ce dossier contient les fichiers de sauvegarde (fichiers "stub") permettant de réutiliser les détections et trajectoires précédemment calculées. Cela évite de recalculer les détections pour chaque exécution, ce qui accélère le développement et les tests.

---
