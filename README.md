# Projet Handball Tracking

## Description
Ce projet vise à détecter et suivre des objets spécifiques (joueurs, gardiens, arbitres et ballon) dans des vidéos de handball en utilisant des modèles YOLO distincts et des outils de suivi. Le projet est conçu pour gérer plusieurs types d'objets à partir de deux datasets distincts, l'un pour les joueurs/gardiens/arbitres et l'autre pour le ballon.

---

## Structure du Projet

### 1. **Fichier `main.py`**
Ce fichier est le point d'entrée principal du projet.  
Il réalise les tâches suivantes :
- Charge les modèles YOLO pour les joueurs/gardiens/arbitres et le ballon.
- Charge les frames d'une vidéo d'entrée.
- Initialise un objet `Tracker` pour gérer la détection et le suivi.
- Effectue la détection des objets et le suivi à travers les frames de la vidéo.
- Sauvegarde la vidéo traitée dans un fichier de sortie.

---

### 2. **Fichier `tracker.py`**
Ce fichier contient la logique principale de détection et de suivi des objets.  
#### **Fonctions principales :**
- **`__init__`** : Initialise les modèles YOLO et le tracker pour le suivi.
- **`detect_frames`** : Effectue la détection des objets dans les frames d'une vidéo en utilisant un modèle donné.
- **`get_object_tracks`** : 
  - Effectue les détections pour les joueurs/gardiens/arbitres et le ballon.
  - Organise les détections en plusieurs catégories (`players`, `goalkeepers`, `referees`, `ball`).
  - Fournit une structure de suivi pour chaque objet détecté.
  - Gère la sauvegarde et le chargement des détections via des fichiers stub.

---

### 3. **Fichiers de Utils**
#### **Fichier `utils/video_utils.py`**
Ce fichier contient des fonctions utilitaires pour gérer les vidéos :
- **`read_video`** : Charge les frames d'une vidéo à partir d'un chemin donné.
- **`save_video`** : Sauvegarde une liste de frames dans un fichier vidéo de sortie.

---

### 4. **Dossier `stubs`**
- Contient les fichiers stub permettant de sauvegarder et de recharger les détections précédemment calculées.
- Utilisé pour éviter des recalculs lors des tests ou des modifications.

---

## Avancements et Modifications

### **Objectifs atteints :**
1. Gestion séparée des détections pour :
   - Joueurs
   - Gardiens
   - Arbitres
   - Ballon
2. Utilisation de deux modèles YOLO distincts :
   - Modèle pour les joueurs/gardiens/arbitres.
   - Modèle pour le ballon.
3. Implémentation d'une structure pour sauvegarder et recharger les détections via des fichiers stub.
4. Séparation claire des classes pour éviter de traiter les gardiens comme des joueurs.

---

## Prochaines étapes
1. Améliorer la visualisation des détections dans les vidéos traitées.
2. Optimiser le traitement des frames pour réduire le temps d'inférence.
3. Ajouter une interface utilisateur pour configurer les modèles et visualiser les résultats.
4. Documenter plus en détail les classes et fonctions pour une meilleure maintenabilité.
