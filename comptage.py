# comptage.py — Le « moteur » du comptage, utilisé par l'application Streamlit (app.py).
# C'est la même logique que jour4_comptage.py et jour5_tableau.py, rangée en fonctions
# pour pouvoir l'appeler depuis une interface :
#   - analyser(...)            : compte les passages sur une vidéo et produit la vidéo annotée + le CSV
#   - tableau_par_tranche(...) : regroupe des passages par tranche horaire (le tableau du jour 5)
#   - charger_tous_les_passages(...) : lit tous les resultats/*_passages.csv
# Tout fonctionne sans internet.

import csv
import math
import shutil
import subprocess
from collections import Counter, defaultdict, deque
from datetime import date, datetime, time as heure_simple, timedelta
from pathlib import Path

import cv2
import pandas as pd

# Classes COCO utilisées -> catégorie (noms sans accents pour OpenCV)
CATEGORIE = {0: "pietons", 1: "deux-roues", 3: "deux-roues", 2: "vehicules", 5: "vehicules", 7: "vehicules"}
ORDRE = ["pietons", "deux-roues", "vehicules"]
NOMS_AFFICHES = {"pietons": "Piétons", "deux-roues": "Deux-roues", "vehicules": "Véhicules"}
COULEUR = {"pietons": (255, 170, 40), "deux-roues": (0, 190, 255), "vehicules": (90, 220, 90)}  # BGR
PERSONNE, DEUX_ROUES = 0, (1, 3)
POLICE = cv2.FONT_HERSHEY_SIMPLEX
IMAGES_VITESSE = 10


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
    h = hauteurs[len(hauteurs) // 2]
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


def points_ligne(ligne, largeur, hauteur):
    """Convertit une ligne en fractions (x1, y1, x2, y2) en deux points en pixels."""
    x1, y1, x2, y2 = ligne
    return (int(x1 * largeur), int(y1 * hauteur)), (int(x2 * largeur), int(y2 * hauteur))


# ---------------------------------------------------------------- outils vidéo
def infos_video(video):
    """Renvoie (fps, largeur, hauteur, nombre d'images) ou None si la vidéo ne s'ouvre pas."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None
    infos = (cap.get(cv2.CAP_PROP_FPS) or 25,
             int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
             int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return infos


def premiere_image(video):
    """Première image de la vidéo (format BGR d'OpenCV), ou None."""
    cap = cv2.VideoCapture(str(video))
    ok, image = cap.read()
    cap.release()
    return image if ok else None


def apercu_ligne(image, ligne):
    """Copie de l'image avec la ligne de passage dessinée, pour la prévisualiser."""
    copie = image.copy()
    h, w = copie.shape[:2]
    a, b = points_ligne(ligne, w, h)
    cv2.line(copie, a, b, (0, 0, 255), 4)
    cv2.circle(copie, a, 8, (0, 0, 255), -1)
    cv2.circle(copie, b, 8, (0, 0, 255), -1)
    return copie


def convertir_h264(source, destination):
    """Ré-encode en H.264 (lisible par les navigateurs) avec ffmpeg. Renvoie True si ça a marché."""
    if shutil.which("ffmpeg") is None:
        return False
    commande = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    return subprocess.run(commande).returncode == 0


def _heure_de_depart(debut):
    if isinstance(debut, heure_simple):
        return datetime.combine(date(1900, 1, 1), debut)
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(str(debut), fmt)
        except ValueError:
            pass
    raise ValueError("L'heure de début doit ressembler à 08:00 ou 08:00:00")


# ---------------------------------------------------------------- analyse d'une vidéo
def analyser(video, model, ligne=(0, 0.5, 1, 0.5), debut="08:00", conf=0.3, seuil_vitesse=2.5,
             inverser=False, dossier="resultats", progression=None):
    """
    Compte les passages de la ligne sur une vidéo.
    - video : chemin de la vidéo
    - model : un modèle YOLO déjà chargé
    - ligne : (x1, y1, x2, y2) en fractions de l'image (0 à 1)
    - debut : heure de début de la vidéo (texte « 08:00 » ou objet datetime.time)
    - progression : fonction appelée régulièrement avec (image_actuelle, total)
    Renvoie un dictionnaire avec les compteurs, la liste des passages et les chemins des fichiers créés.
    """
    video = Path(video)
    infos = infos_video(video)
    if infos is None:
        raise ValueError(f"Impossible d'ouvrir la vidéo : {video}")
    fps, largeur, hauteur, total = infos
    A, B = points_ligne(ligne, largeur, hauteur)
    if A == B:
        raise ValueError("Les deux points de la ligne sont identiques.")
    depart = _heure_de_depart(debut)

    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    nom = video.stem
    chemin_brut = dossier / f"{nom}_brut.mp4"
    chemin_video = dossier / f"{nom}_annotee.mp4"
    chemin_csv = dossier / f"{nom}_passages.csv"

    sortie = cv2.VideoWriter(str(chemin_brut), cv2.VideoWriter_fourcc(*"mp4v"), fps, (largeur, hauteur))

    dernier_centre = {}
    pistes = defaultdict(lambda: deque(maxlen=IMAGES_VITESSE))
    historique = defaultdict(Counter)
    conducteurs, rapides, deja_compte = set(), set(), set()
    compteurs = {cat: {"entrees": 0, "sorties": 0} for cat in ORDRE}
    evenements = []
    flash = 0
    n = 0

    # persist=False : chaque vidéo repart avec un suivi neuf (IDs qui recommencent à 1)
    for n, r in enumerate(model.track(str(video), stream=True, persist=False, classes=list(CATEGORIE),
                                      conf=conf, verbose=False), start=1):
        image = r.orig_img.copy()
        temps = n / fps
        heure = depart + timedelta(seconds=temps)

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
                    if i not in rapides and any(part_dans(b, z) >= 0.6 for z in zones):
                        conducteurs.add(i)
                    if i in conducteurs:
                        cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (150, 150, 150), 1)
                        continue
                    if v >= seuil_vitesse:
                        rapides.add(i)

                historique[i][CATEGORIE[c]] += 1
                cat = "deux-roues" if i in rapides else historique[i].most_common(1)[0][0]

                if i in dernier_centre:
                    avant, apres = cote(dernier_centre[i], A, B), cote(centre, A, B)
                    if avant * apres < 0 and face_au_segment(centre, A, B):
                        sens = "entrees" if (apres > 0) != inverser else "sorties"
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

                cv2.rectangle(image, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COULEUR[cat], 2)
                etiquette(image, f"{i} {cat}", b[0], b[1], COULEUR[cat])
                cv2.circle(image, (int(centre[0]), int(centre[1])), 4, (0, 255, 255), -1)

        cv2.line(image, A, B, (0, 220, 0) if flash > 0 else (0, 0, 255), 3)
        flash = max(0, flash - 1)
        lignes = [f"Heure {heure.strftime('%H:%M:%S')}"]
        lignes += [f"{cat}: entrees {val['entrees']}  sorties {val['sorties']}" for cat, val in compteurs.items()]
        panneau(image, lignes)
        sortie.write(image)

        if progression is not None and (n % 10 == 0 or n == total):
            progression(n, total)

    sortie.release()

    # Vidéo lisible dans le navigateur (H.264). Si ffmpeg échoue, on garde la version brute.
    if convertir_h264(chemin_brut, chemin_video):
        chemin_brut.unlink(missing_ok=True)
        lisible = True
    else:
        chemin_brut.replace(chemin_video)
        lisible = False

    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video", "heure", "temps_s", "id", "categorie", "sens"])
        w.writeheader()
        w.writerows(evenements)

    return {
        "video_source": str(video),
        "compteurs": compteurs,
        "evenements": evenements,
        "chemin_video": chemin_video,
        "chemin_csv": chemin_csv,
        "video_lisible_navigateur": lisible,
        "images": n,
        "conducteurs": len(conducteurs),
        "rapides": len(rapides),
    }


# ---------------------------------------------------------------- tableau par tranche horaire
def charger_tous_les_passages(dossier="resultats"):
    """Lit tous les *_passages.csv d'un dossier et les met dans un seul tableau (peut être vide)."""
    morceaux = []
    for f in sorted(Path(dossier).glob("*_passages.csv")):
        d = pd.read_csv(f)
        if not d.empty:
            morceaux.append(d)
    if not morceaux:
        return pd.DataFrame(columns=["video", "heure", "temps_s", "id", "categorie", "sens"])
    return pd.concat(morceaux, ignore_index=True)


def tableau_par_tranche(passages, pas=60):
    """
    Regroupe les passages par tranche de `pas` minutes.
    Colonnes : pietons, deux-roues, vehicules, entrees, sorties, total (+ une ligne TOTAL).
    Renvoie None s'il n'y a aucun passage.
    """
    df = pd.DataFrame(passages)
    if df.empty:
        return None
    heures = pd.to_datetime(df["heure"], format="%H:%M:%S")
    debut_tranche = heures.dt.floor(f"{pas}min")
    fin_tranche = debut_tranche + timedelta(minutes=pas)
    df["tranche"] = debut_tranche.dt.strftime("%H:%M") + " - " + fin_tranche.dt.strftime("%H:%M")

    par_categorie = pd.crosstab(df["tranche"], df["categorie"]).reindex(columns=ORDRE, fill_value=0)
    par_sens = pd.crosstab(df["tranche"], df["sens"]).reindex(columns=["entrees", "sorties"], fill_value=0)
    tableau = par_categorie.join(par_sens)
    tableau["total"] = par_categorie.sum(axis=1)
    tableau = tableau.sort_index()
    tableau.loc["TOTAL"] = tableau.sum()
    tableau.index.name = "tranche"
    return tableau
