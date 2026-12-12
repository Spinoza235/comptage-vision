# jour5_tableau.py — Jour 5 : le tableau par heure
# Regroupe tous les fichiers resultats/*_passages.csv (créés par jour4_comptage.py)
# et compte les passages par tranche horaire et par catégorie.
#
# Utilisation (fonctionne sans internet) :
#   python jour5_tableau.py              -> tranches d'une heure (08:00-09:00, ...)
#   python jour5_tableau.py --pas 15     -> tranches de 15 minutes
#   python jour5_tableau.py --pas 1      -> tranches d'une minute (utile pour des vidéos courtes)
#
# Résultat : affiché dans le terminal + enregistré dans resultats/tableau_par_heure.csv
# (le fichier s'ouvre avec LibreOffice Calc ou Excel)

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

CATEGORIES = ["pietons", "deux-roues", "vehicules"]

parser = argparse.ArgumentParser(description="Tableau des passages par tranche horaire")
parser.add_argument("--pas", type=int, default=60, help="taille d'une tranche, en minutes (défaut : 60)")
parser.add_argument("--dossier", default="resultats", help="dossier contenant les *_passages.csv")
args = parser.parse_args()

if args.pas <= 0:
    sys.exit("--pas doit être un nombre de minutes positif.")

# ---------------------------------------------------------------- 1. lire tous les CSV
fichiers = sorted(Path(args.dossier).glob("*_passages.csv"))
if not fichiers:
    sys.exit(f"Aucun fichier *_passages.csv dans {args.dossier}/. Lance d'abord jour4_comptage.py.")

morceaux = []
for f in fichiers:
    d = pd.read_csv(f)
    print(f"  {f.name} : {len(d)} passages")
    if not d.empty:
        morceaux.append(d)
if not morceaux:
    sys.exit("Tous les fichiers sont vides : aucun passage à regrouper.")

df = pd.concat(morceaux, ignore_index=True)

# ---------------------------------------------------------------- 2. ranger chaque passage dans sa tranche
heures = pd.to_datetime(df["heure"], format="%H:%M:%S")
debut_tranche = heures.dt.floor(f"{args.pas}min")
fin_tranche = debut_tranche + timedelta(minutes=args.pas)
df["tranche"] = debut_tranche.dt.strftime("%H:%M") + " - " + fin_tranche.dt.strftime("%H:%M")

# ---------------------------------------------------------------- 3. compter
par_categorie = pd.crosstab(df["tranche"], df["categorie"]).reindex(columns=CATEGORIES, fill_value=0)
par_sens = pd.crosstab(df["tranche"], df["sens"]).reindex(columns=["entrees", "sorties"], fill_value=0)

tableau = par_categorie.join(par_sens)
tableau["total"] = par_categorie.sum(axis=1)
tableau = tableau.sort_index()
tableau.loc["TOTAL"] = tableau.sum()
tableau.index.name = "tranche"

# ---------------------------------------------------------------- 4. afficher et enregistrer
sortie = Path(args.dossier) / "tableau_par_heure.csv"
tableau.to_csv(sortie, encoding="utf-8")

print()
print(tableau.to_string())
print()
print(f"Tableau enregistré -> {sortie}")
