# jour3_ligne.py — Jour 3 : compter les objets qui TRAVERSENT une ligne de passage
# On ne compte plus « tous les objets vus », mais seulement ceux qui franchissent la ligne,
# et on note le SENS : entrées ou sorties. Chaque passage est aussi enregistré dans un fichier CSV
# (heure dans la vidéo, ID, type, sens) : il servira au tableau par heure du jour 5.
#
# Utilisation (fonctionne sans internet) :
#   python jour3_ligne.py                                       -> vidéo de test, ligne horizontale au milieu
#   python jour3_ligne.py videos/ma_video.mp4                   -> ta propre vidéo
#   python jour3_ligne.py videos/ma_video.mp4 --ligne 0.5,0,0.5,1   -> ligne verticale au milieu
#   python jour3_ligne.py videos/ma_video.mp4 --inverser        -> échange « entrées » et « sorties »
#   python jour3_ligne.py videos/ma_video.mp4 --modele yolo11s.pt   -> modèle plus précis (plus lent)
#
# La ligne se donne en FRACTIONS de l'image : x1,y1,x2,y2 entre 0 et 1.
#   0,0.5,1,0.5  = de gauche à droite, à mi-hauteur (par défaut)
#   0.5,0,0.5,1  = de haut en bas, à mi-largeur
#
# Résultats : sortie_ligne.mp4 (vidéo annotée) et evenements.csv (liste des passages)

import argparse
import csv
import sys
import time
from collections import defaultdict

import cv2
from ultralytics import YOLO

# Classes du jeu COCO qui nous intéressent (numéro -> nom affiché, sans accents pour OpenCV)
CLASSES = {0: "personnes", 1: "velos", 2: "voitures", 3: "motos", 5: "bus", 7: "camions"}


def cote(p, a, b):
    """De quel côté de la ligne AB se trouve le point p ? (> 0 d'un côté, < 0 de l'autre)"""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def face_au_segment(p, a, b):
    """Vrai si p est « en face » du segment AB (et pas à côté, au-delà de ses extrémités)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return 0 <= t <= 1


# ---------------------------------------------------------------- paramètres
parser = argparse.ArgumentParser(description="Comptage avec ligne de passage")
parser.add_argument("video", nargs="?", default="videos/person-bicycle-car-detection.mp4")
parser.add_argument("--modele", default="yolo11n.pt")
parser.add_argument("--ligne", default="0,0.5,1,0.5", help="x1,y1,x2,y2 en fractions (0 à 1)")
parser.add_argument("--inverser", action="store_true", help="échange entrées et sorties")
args = parser.parse_args()

try:
    x1, y1, x2, y2 = (float(v) for v in args.ligne.split(","))
except ValueError:
    sys.exit("--ligne doit ressembler à 0,0.5,1,0.5")

# ---------------------------------------------------------------- vidéo
cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    sys.exit(f"Impossible d'ouvrir la vidéo : {args.video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

A = (int(x1 * largeur), int(y1 * hauteur))
B = (int(x2 * largeur), int(y2 * hauteur))
if A == B:
    sys.exit("Les deux points de la ligne sont identiques.")

sortie = cv2.VideoWriter("sortie_ligne.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (largeur, hauteur))
model = YOLO(args.modele)

# ---------------------------------------------------------------- mémoire du comptage
dernier_centre = {}                     # ID -> position du centre à l'image précédente
deja_compte = set()                     # (ID, sens) : évite de compter 2 fois le même passage
compteurs = defaultdict(lambda: {"entrees": 0, "sorties": 0})
evenements = []                         # une ligne par passage, pour le CSV
flash = 0                               # la ligne devient verte quelques images après un passage

print(f"Vidéo : {args.video} ({largeur}x{hauteur}, {total} images) — modèle : {args.modele}")
print(f"Ligne : de {A} à {B}")
debut = time.time()
n = 0

for n, r in enumerate(model.track(args.video, stream=True, persist=True,
                                  classes=list(CLASSES), verbose=False), start=1):
    image = r.plot()
    temps = n / fps  # secondes depuis le début de la vidéo

    if r.boxes.id is not None:
        for box, c, i in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.id.int().tolist()):
            centre = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

            if i in dernier_centre:
                avant, apres = cote(dernier_centre[i], A, B), cote(centre, A, B)
                # Changement de signe = l'objet est passé de l'autre côté de la ligne
                if avant * apres < 0 and face_au_segment(centre, A, B):
                    sens = "entrees" if (apres > 0) != args.inverser else "sorties"
                    if (i, sens) not in deja_compte:
                        deja_compte.add((i, sens))
                        nom = CLASSES[c]
                        compteurs[nom][sens] += 1
                        evenements.append({"temps_s": round(temps, 2), "id": i, "type": nom, "sens": sens})
                        flash = 8

            dernier_centre[i] = centre
            cv2.circle(image, (int(centre[0]), int(centre[1])), 4, (0, 255, 255), -1)

    # La ligne : rouge normalement, verte juste après un passage
    cv2.line(image, A, B, (0, 220, 0) if flash > 0 else (0, 0, 255), 3)
    flash = max(0, flash - 1)

    # Panneau des compteurs
    lignes = [f"{nom}: entrees {v['entrees']}  sorties {v['sorties']}" for nom, v in compteurs.items()]
    if not lignes:
        lignes = ["aucun passage pour l'instant"]
    cv2.rectangle(image, (10, 10), (400, 20 + 28 * len(lignes)), (22, 22, 38), -1)
    for k, texte in enumerate(lignes):
        cv2.putText(image, texte, (20, 38 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    sortie.write(image)
    if n % 30 == 0:
        print(f"  {n}/{total} images traitées...", end="\r")

sortie.release()

# ---------------------------------------------------------------- fichier CSV des passages
with open("evenements.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["temps_s", "id", "type", "sens"])
    w.writeheader()
    w.writerows(evenements)

duree = time.time() - debut
print(f"\nTerminé en {duree:.0f} s ({n / max(duree, 1e-6):.1f} images/s).")
if compteurs:
    print("Passages de la ligne :")
    for nom, v in compteurs.items():
        print(f"  - {nom} : {v['entrees']} entrées, {v['sorties']} sorties")
else:
    print("Aucun objet n'a traversé la ligne. Essaie une autre position avec --ligne.")
print(f"{len(evenements)} passages enregistrés dans evenements.csv")
print("Vidéo annotée : sortie_ligne.mp4")
