# jour4_comptage.py — Jour 4 : comptage fiable avec ligne de passage
# Améliorations par rapport au jour 3 :
#   1. Les conducteurs de moto/vélo ne sont plus comptés comme piétons, de deux façons :
#      a) la « personne » est assise sur un deux-roues détecté  -> conducteur, ignoré
#         (c'est le deux-roues lui-même qui est compté) ;
#      b) la « personne » va trop vite pour marcher (moto cachée ou non détectée)
#         -> comptée comme « deux-roues ».
#      La vitesse est mesurée en « hauteurs de corps par seconde » : un piéton fait environ 1,
#      une moto 4 à 6. Cela marche quel que soit l'angle ou la distance de la caméra.
#   2. Trois catégories simples : pietons, deux-roues (motos + vélos), vehicules (voitures + bus + camions).
#      Chaque objet garde la catégorie qu'il a eue LE PLUS SOUVENT.
#   3. Les résultats sont nommés automatiquement d'après la vidéo, dans le dossier resultats/.
#   4. Option --debut : l'heure à laquelle la vidéo a été filmée. Chaque passage reçoit une vraie
#      heure et une horloge défile sur la vidéo. Sert au tableau par heure du jour 5.
#
# Utilisation (fonctionne sans internet) :
#   python jour4_comptage.py videos/rue01.mp4 --ligne 0.5,0.45,0.5,0.85 --debut 08:00
#   python jour4_comptage.py videos/rue09.mp4 --ligne 0,0.55,1,0.55 --debut 12:30
#   Options :
#     --modele yolo11s.pt   modèle plus précis (plus lent)
#     --conf 0.3            confiance minimale de détection
#     --vitesse 2.5         au-delà (hauteurs de corps / seconde), une « personne » est sur un deux-roues
#     --debug               affiche la vitesse de chaque objet sur la vidéo (pour régler --vitesse)
#     --inverser            échange entrées et sorties
#
# La ligne se donne en FRACTIONS de l'image : x1,y1,x2,y2 entre 0 et 1.
# Résultats : resultats/<nom>_annotee.mp4 et resultats/<nom>_passages.csv

import argparse
import csv
import math
import sys
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from ultralytics import YOLO

# Classes COCO utilisées -> catégorie affichée (noms sans accents pour OpenCV)
CATEGORIE = {0: "pietons", 1: "deux-roues", 3: "deux-roues", 2: "vehicules", 5: "vehicules", 7: "vehicules"}
ORDRE = ["pietons", "deux-roues", "vehicules"]
COULEUR = {"pietons": (255, 170, 40), "deux-roues": (0, 190, 255), "vehicules": (90, 220, 90)}  # BGR
PERSONNE, DEUX_ROUES = 0, (1, 3)
POLICE = cv2.FONT_HERSHEY_SIMPLEX
IMAGES_VITESSE = 10   # nombre d'images utilisées pour mesurer la vitesse (environ 1/3 de seconde)


# ---------------------------------------------------------------- géométrie
def cote(p, a, b):
    """De quel côté de la ligne AB se trouve le point p ? (> 0 d'un côté, < 0 de l'autre)"""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def face_au_segment(p, a, b):
    """Vrai si p est « en face » du segment AB (et pas au-delà de ses extrémités)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    return 0 <= t <= 1


def zone_conducteur(b):
    """Zone où se trouve normalement le conducteur : la boîte du deux-roues, agrandie vers le haut."""
    bx1, by1, bx2, by2 = b
    w, h = bx2 - bx1, by2 - by1
    return (bx1 - 0.15 * w, by1 - 1.2 * h, bx2 + 0.15 * w, by2 + 0.1 * h)


def part_dans(b, z):
    """Part (0 à 1) de la boîte b qui se trouve à l'intérieur de la zone z."""
    ix = max(0.0, min(b[2], z[2]) - max(b[0], z[0]))
    iy = max(0.0, min(b[3], z[3]) - max(b[1], z[1]))
    aire = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / aire


def vitesse(piste):
    """Vitesse en « hauteurs de boîte par seconde », sur les dernières images d'un objet."""
    if len(piste) < 6:
        return 0.0
    t_a, xa, ya, _ = piste[0]
    t_b, xb, yb, _ = piste[-1]
    hauteurs = sorted(e[3] for e in piste)
    h = hauteurs[len(hauteurs) // 2]          # hauteur médiane : peu sensible aux erreurs
    dt = t_b - t_a
    if dt <= 0 or h <= 0:
        return 0.0
    return math.hypot(xb - xa, yb - ya) / dt / h


# ---------------------------------------------------------------- dessin
def etiquette(img, texte, x, y, couleur):
    (tw, th), _ = cv2.getTextSize(texte, POLICE, 0.55, 2)
    y = max(int(y), th + 6)
    x = int(x)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y), couleur, -1)
    cv2.putText(img, texte, (x + 4, y - 5), POLICE, 0.55, (0, 0, 0), 2)


def panneau(img, lignes):
    hauteur_panneau = 20 + 30 * len(lignes)
    cv2.rectangle(img, (10, 10), (380, hauteur_panneau), (38, 22, 22), -1)
    for k, texte in enumerate(lignes):
        cv2.putText(img, texte, (22, 40 + 30 * k), POLICE, 0.65, (255, 255, 255), 2)


# ---------------------------------------------------------------- paramètres
parser = argparse.ArgumentParser(description="Comptage piétons / deux-roues / véhicules avec ligne de passage")
parser.add_argument("video")
parser.add_argument("--ligne", default="0,0.5,1,0.5", help="x1,y1,x2,y2 en fractions (0 à 1)")
parser.add_argument("--debut", default="08:00", help="heure du début de la vidéo, ex. 08:00 ou 17:45:30")
parser.add_argument("--modele", default="yolo11n.pt")
parser.add_argument("--conf", type=float, default=0.3, help="confiance minimale (0 à 1)")
parser.add_argument("--vitesse", type=float, default=2.5,
                    help="vitesse (hauteurs de corps / s) au-delà de laquelle une personne est sur un deux-roues")
parser.add_argument("--debug", action="store_true", help="affiche la vitesse de chaque objet")
parser.add_argument("--inverser", action="store_true", help="échange entrées et sorties")
args = parser.parse_args()

try:
    x1, y1, x2, y2 = (float(v) for v in args.ligne.split(","))
except ValueError:
    sys.exit("--ligne doit ressembler à 0,0.5,1,0.5")

debut = None
for fmt in ("%H:%M", "%H:%M:%S"):
    try:
        debut = datetime.strptime(args.debut, fmt)
        break
    except ValueError:
        pass
if debut is None:
    sys.exit("--debut doit ressembler à 08:00 ou 08:00:00")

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

nom = Path(args.video).stem
dossier = Path("resultats")
dossier.mkdir(exist_ok=True)
chemin_video = dossier / f"{nom}_annotee.mp4"
chemin_csv = dossier / f"{nom}_passages.csv"

sortie = cv2.VideoWriter(str(chemin_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (largeur, hauteur))
model = YOLO(args.modele)

# ---------------------------------------------------------------- mémoire du comptage
dernier_centre = {}                                        # ID -> centre à l'image précédente
pistes = defaultdict(lambda: deque(maxlen=IMAGES_VITESSE))  # ID -> dernières positions (temps, x, y, h)
historique = defaultdict(Counter)                          # ID -> combien de fois vu dans chaque catégorie
conducteurs = set()      # « personnes » assises sur un deux-roues détecté : ignorées
rapides = set()          # « personnes » trop rapides pour marcher : comptées comme deux-roues
deja_compte = set()      # (ID, sens) déjà comptés
compteurs = {cat: {"entrees": 0, "sorties": 0} for cat in ORDRE}
evenements = []
flash = 0

print(f"Vidéo : {args.video} ({largeur}x{hauteur}, {total} images) — modèle : {args.modele}")
print(f"Ligne : de {A} à {B} — début : {debut.strftime('%H:%M:%S')} — seuil vitesse : {args.vitesse}")
t0 = time.time()
n = 0

for n, r in enumerate(model.track(args.video, stream=True, persist=True, classes=list(CATEGORIE),
                                  conf=args.conf, verbose=False), start=1):
    image = r.orig_img.copy()
    temps = n / fps
    heure = debut + timedelta(seconds=temps)

    if r.boxes.id is not None:
        boites = r.boxes.xyxy.tolist()
        classes = r.boxes.cls.int().tolist()
        ids = r.boxes.id.int().tolist()
        zones = [zone_conducteur(b) for b, c in zip(boites, classes) if c in DEUX_ROUES]

        for b, c, i in zip(boites, classes, ids):
            centre = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            pistes[i].append((temps, centre[0], centre[1], b[3] - b[1]))
            v = vitesse(pistes[i])

            if c == PERSONNE:
                # a) assise sur un deux-roues détecté -> conducteur, on l'ignore
                if i not in rapides and any(part_dans(b, z) >= 0.6 for z in zones):
                    conducteurs.add(i)
                if i in conducteurs:
                    cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (150, 150, 150), 1)
                    continue
                # b) trop rapide pour marcher -> c'est un deux-roues dont on ne voit pas l'engin
                if v >= args.vitesse:
                    rapides.add(i)

            # Catégorie : forcée à « deux-roues » pour les personnes rapides,
            # sinon la catégorie la plus fréquente pour cet objet
            historique[i][CATEGORIE[c]] += 1
            cat = "deux-roues" if i in rapides else historique[i].most_common(1)[0][0]

            # A-t-il traversé la ligne ?
            if i in dernier_centre:
                avant, apres = cote(dernier_centre[i], A, B), cote(centre, A, B)
                if avant * apres < 0 and face_au_segment(centre, A, B):
                    sens = "entrees" if (apres > 0) != args.inverser else "sorties"
                    if (i, sens) not in deja_compte:
                        deja_compte.add((i, sens))
                        compteurs[cat][sens] += 1
                        evenements.append({
                            "video": nom,
                            "heure": heure.strftime("%H:%M:%S"),
                            "temps_s": round(temps, 2),
                            "id": i,
                            "categorie": cat,
                            "sens": sens,
                        })
                        flash = 8
            dernier_centre[i] = centre

            # Dessin
            texte = f"{i} {cat}" + (f" v={v:.1f}" if args.debug else "")
            cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COULEUR[cat], 2)
            etiquette(image, texte, b[0], b[1], COULEUR[cat])
            cv2.circle(image, (int(centre[0]), int(centre[1])), 4, (0, 255, 255), -1)

    cv2.line(image, A, B, (0, 220, 0) if flash > 0 else (0, 0, 255), 3)
    flash = max(0, flash - 1)

    lignes = [f"Heure {heure.strftime('%H:%M:%S')}"]
    lignes += [f"{cat}: entrees {val['entrees']}  sorties {val['sorties']}" for cat, val in compteurs.items()]
    panneau(image, lignes)

    sortie.write(image)
    if n % 30 == 0:
        print(f"  {n}/{total} images traitées...", end="\r")

sortie.release()

with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["video", "heure", "temps_s", "id", "categorie", "sens"])
    w.writeheader()
    w.writerows(evenements)

duree = time.time() - t0
print(f"\nTerminé en {duree:.0f} s ({n / max(duree, 1e-6):.1f} images/s).")
print("Passages de la ligne :")
for cat, val in compteurs.items():
    print(f"  - {cat} : {val['entrees']} entrées, {val['sorties']} sorties")
print(f"Conducteurs sur un deux-roues détecté (ignorés) : {len(conducteurs)}")
print(f"Personnes trop rapides (comptées en deux-roues) : {len(rapides)}")
print(f"{len(evenements)} passages -> {chemin_csv}")
print(f"Vidéo annotée -> {chemin_video}")
