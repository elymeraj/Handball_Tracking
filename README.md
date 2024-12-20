# Handball Tracking
**Travaillé par :**
`Eldis YMERAJ` et `Redwan OMARI`
---

---

## 1. Structure du Projet

Voici la structure du projet et une description des principaux dossiers et fichiers :

- **Presentation_handball.pdf** : Présentation du projet.
- **README.md** : Documentation du projet.
- **requirements.txt** : Liste des dépendances nécessaires au projet.
- **main.py** : Fichier principal pour exécuter le projet.
- **input_videos/** : Contient les vidéos d'entrée et les images pour l'homographie.
  - `video1.mp4`, `video2.mp4`, `video3_sh.mp4` : Vidéos utilisées pour tester le projet.
  - `field.jpg`, `court.jpg` : Images de terrain pour l'homographie.
- **output_videos/** : Contient les vidéos annotées en sortie.
  - `output_video.avi` : Vidéo annotée avec interpolation uniquement.
  - `output_video_kal.avi` : Vidéo annotée avec filtre de Kalman.
  - `output_video_kal_v2.avi` : Vidéo annotée avec une version améliorée du filtre de Kalman.
  - `output_interpolation.avi` : Vidéo annotée en utilisant uniquement l'interpolation.
- **models/** : Contient les modèles YOLO pré-entraînés.
  - `best.pt` : Modèle pour détecter les joueurs, gardiens, et arbitres.
  - `best_ball_fin_53.pt` : Modèle pour le ballon (optimisé).
  - `best_ball.pt` : Modèle pour le ballon (moins performant).
  - `best_keypoints.pt` : Modèle pour détecter les points clés du terrain.
- **stubs/** : Contient les fichiers temporaires, comme `tracks.pkl`, pour éviter de recalculer les détections.
- **trackers/** : Contient les fichiers pour le suivi d'objets.
  - `kalman.py` : Implémentation du filtre de Kalman.
  - `tracker.py` : Classe principale pour le suivi des objets.
  - `__init__.py` : Initialisation du module `trackers`.
- **training/** : Contient les notebooks pour entraîner les modèles YOLO.
  - `handball_training.ipynb`, `train_ball_detector.ipynb`, etc. : Notebooks pour entraîner les modèles.
- **utils/** : Contient les utilitaires pour manipuler les vidéos et les boîtes englobantes.
  - `video_utils.py` : Fonctions pour lire et sauvegarder les vidéos.
  - `bbox_utils.py` : Fonctions pour gérer les boîtes englobantes (barycentre, largeur, position au sol).
  - `__init__.py` : Initialisation du module `utils`.
- **yolo_detect.py** : Script pour appliquer les modèles YOLO sur une vidéo et extraire les résultats.
- **test_keypoints.ipynb** : Notebook pour tester l'homographie et les points clés du terrain.


---


## Prérequis
- **Python 3.8+** doit être installé sur votre machine.
- Un environnement virtuel est recommandé pour isoler les dépendances.
- Les librairies nécessaires sont listées dans le fichier `requirements.txt`.

---

## 1. Cloner le Projet

Clonez le projet depuis le dépôt GitLab avec l'une des commandes suivantes :

**Option SSH :**
```bash
git clone git@git.unicaen.fr:ymeraj241/handball_tracking.git
```
**Option HTTPS :**
```bash
git clone https://git.unicaen.fr/ymeraj241/handball_tracking.git
```
Accédez au répertoire cloné :
```bash
cd handball_tracking
```

---

## 2. Installer les Librairies Requises
Toutes les dépendances nécessaires sont listées dans requirements.txt. Vous pouvez les installer avec :

Sous environnement virtuel (recommandé) :
```bash
python3 -m venv venv
source venv/bin/activate  # Sous Linux/macOS
venv\Scripts\activate    # Sous Windows
pip install -r requirements.txt
```
Installation directe sans environnement virtuel :
```bash
pip install -r requirements.txt
```
**Remarque :** Si vous avez plusieurs versions de Python, utilisez python3 et pip3.

---
## 3. Exécution du Projet

Une fois les librairies installées, vous pouvez lancer le projet avec la commande suivante :
```bash
python main.py
```
ou
```bash
python3 main.py
```
**Le rsultat d'exécutionsera sauvegardé dans le dossier output_videos**

### Vidéo de Sortie
Par défaut, la vidéo annotée sera sauvegardée sous le nom output_video.avi.
Vous pouvez changer le nom ou la vidéo d'entrée directement dans le fichier main.py.

---

## 4. Choisir une Vidéo d'Entrée
Les vidéos d'entrée sont stockées dans le dossier input_videos. Vous trouverez à l'intérieur des exemples comme :

video1.mp4
video2.mp4
video3_sh.mp4

Pour utiliser une autre vidéo comme entrée :

Ouvrez le fichier `main.py`.
Modifiez la ligne correspondante à la vidéo d'entrée, par exemple :
```bash
input_video = "input_videos/video1.avi"
```
Sauvegardez et relancez le script.


---

## La commande complete
```bash
# Cloner le projet
git clone https://git.unicaen.fr/ymeraj241/handball_tracking.git
cd handball_tracking

# Installer les librairies
pip install -r requirements.txt

# Exécuter le projet
python main.py
```