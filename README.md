# Handball Tracking
**Travaillé par :**
`Eldis YMERAJ` et `Redwan OMARI`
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