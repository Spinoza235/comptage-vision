# jour2_suivi.py — Jour 2 : détecter ET suivre les personnes et véhicules sur une vidéo
# Chaque objet reçoit un numéro (ID) qu'il garde d'une image à l'autre.
# On compte combien d'objets DIFFÉRENTS sont passés dans la vidéo.
#
# Utilisation (fonctionne sans internet) :
#   python jour2_suivi.py                                  -> vidéo de test par défaut
#   python jour2_suivi.py videos/ma_video.mp4              -> ta propre vidéo
#   python jour2_suivi.py videos/ma_video.mp4 yolo11s.pt   -> modèle plus précis (plus lent)
# Résultat : le fichier sortie_suivi.mp4 (à ouvrir avec VLC ou le lecteur vidéo d'Ubuntu)

import sys
import time
from collections import defaultdict

import cv2
from ultralytics import YOLO

# Classes du jeu COCO qui nous intéressent (numéro -> nom affiché, sans accents pour OpenCV)
CLASSES = {0: "personnes", 1: "velos", 2: "voitures", 3: "motos", 5: "bus", 7: "camions"}

video = sys.argv[1] if len(sys.argv) > 1 else "videos/person-bicycle-car-detection.mp4"
modele = sys.argv[2] if len(sys.argv) > 2 else "yolo11n.pt"

# Lire les caractéristiques de la vidéo (taille, images par seconde, nombre d'images)
cap = cv2.VideoCapture(video)
if not cap.isOpened():
    sys.exit(f"Impossible d'ouvrir la vidéo : {video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

sortie = cv2.VideoWriter("sortie_suivi.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (largeur, hauteur))
model = YOLO(modele)

# Pour chaque classe : l'ensemble des IDs déjà vus (un set ne garde pas les doublons)
vus = defaultdict(set)

print(f"Vidéo : {video} ({largeur}x{hauteur}, {total} images) — modèle : {modele}")
debut = time.time()

for n, r in enumerate(model.track(video, stream=True, persist=True,
                                  classes=list(CLASSES), verbose=False), start=1):
    image = r.plot()  # dessine les cadres + le nom + l'ID de chaque objet

    # Enregistrer les IDs vus sur cette image
    if r.boxes.id is not None:
        for c, i in zip(r.boxes.cls.int().tolist(), r.boxes.id.int().tolist()):
            vus[CLASSES[c]].add(i)

    # Panneau des compteurs en haut à gauche
    lignes = [f"{nom} : {len(ids)}" for nom, ids in vus.items()]
    cv2.rectangle(image, (10, 10), (230, 20 + 28 * max(len(lignes), 1)), (22, 22, 38), -1)
    for k, texte in enumerate(lignes):
        cv2.putText(image, texte, (20, 38 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    sortie.write(image)
    if n % 30 == 0:
        print(f"  {n}/{total} images traitées...", end="\r")

sortie.release()
duree = time.time() - debut

print(f"\nTerminé en {duree:.0f} s ({n / duree:.1f} images/s).")
print("Objets différents vus dans la vidéo :")
for nom, ids in vus.items():
    print(f"  - {nom} : {len(ids)}")
print("Vidéo annotée : sortie_suivi.mp4")
