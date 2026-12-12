# app.py — Jours 6 et 7 : l'application de démonstration (Streamlit)
# Le client choisit ou dépose une vidéo, place la ligne de passage, lance le comptage,
# puis voit la vidéo annotée, les compteurs et le tableau par heure. Tout reste sur l'ordinateur.
#
# Lancer :   streamlit run app.py
# Puis ouvrir l'adresse affichée (en général http://localhost:8501)
# Besoin de : comptage.py dans le même dossier, yolo11n.pt / yolo11s.pt, ffmpeg.

import datetime as dt
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

import comptage as cp

DOSSIER_VIDEOS = Path("videos")
DOSSIER_RESULTATS = Path("resultats")
MODELES = {"Rapide (yolo11n)": "yolo11n.pt", "Précis (yolo11s)": "yolo11s.pt"}
PAS = {"1 heure": 60, "15 minutes": 15, "1 minute": 1}

st.set_page_config(page_title="ZakiCortex — Comptage", page_icon="🚦", layout="wide")


@st.cache_resource
def charger_modele(chemin):
    """Charge le modèle une seule fois, puis le garde en mémoire."""
    return YOLO(chemin)


def afficher_compteurs(compteurs):
    """Une case par catégorie + une case total."""
    colonnes = st.columns(len(cp.ORDRE) + 1)
    total = 0
    for col, cat in zip(colonnes, cp.ORDRE):
        e, s = compteurs[cat]["entrees"], compteurs[cat]["sorties"]
        total += e + s
        col.metric(cp.NOMS_AFFICHES[cat], e + s, help=f"{e} entrées, {s} sorties")
    colonnes[-1].metric("Total", total)


def afficher_tableau(passages, cle):
    """Tableau par tranche horaire + graphique, avec choix de la taille des tranches."""
    choix = st.radio("Taille des tranches", list(PAS), horizontal=True, key=f"pas_{cle}")
    tableau = cp.tableau_par_tranche(passages, PAS[choix])
    if tableau is None:
        st.info("Aucun passage enregistré pour l'instant.")
        return None
    affichage = tableau.rename(columns={**cp.NOMS_AFFICHES, "entrees": "Entrées", "sorties": "Sorties", "total": "Total"})
    st.dataframe(affichage)
    graphique = tableau.drop(index="TOTAL")[cp.ORDRE].rename(columns=cp.NOMS_AFFICHES)
    st.bar_chart(graphique)
    return tableau


# ================================================================= barre latérale : réglages
with st.sidebar:
    st.header("1. La vidéo")
    source = st.radio("Source", ["Mes vidéos (dossier videos/)", "Déposer une vidéo"])
    video = None
    if source.startswith("Mes vidéos"):
        fichiers = sorted(p.name for p in DOSSIER_VIDEOS.glob("*.mp4"))
        if fichiers:
            video = DOSSIER_VIDEOS / st.selectbox("Vidéo", fichiers)
        else:
            st.info("Aucune vidéo .mp4 dans le dossier videos/.")
    else:
        envoi = st.file_uploader("Vidéo (mp4, mov, avi, mkv)", type=["mp4", "mov", "avi", "mkv"])
        if envoi is not None:
            DOSSIER_VIDEOS.mkdir(exist_ok=True)
            video = DOSSIER_VIDEOS / Path(envoi.name).name
            if not video.exists() or video.stat().st_size != envoi.size:
                video.write_bytes(envoi.getbuffer())

    st.header("2. La ligne de passage")
    orientation = st.radio("Orientation", ["Horizontale", "Verticale"], horizontal=True)
    position = st.slider("Position", 0.0, 1.0, 0.5, 0.01,
                         help="Horizontale : 0 = en haut, 1 = en bas. Verticale : 0 = à gauche, 1 = à droite.")
    debut_l, fin_l = st.slider("Longueur de la ligne", 0.0, 1.0, (0.0, 1.0), 0.01)
    inverser = st.checkbox("Inverser entrées et sorties")

    st.header("3. Réglages")
    heure_debut = st.time_input("Heure de début de la vidéo", dt.time(8, 0), step=60)
    nom_modele = st.selectbox("Modèle", list(MODELES))
    with st.expander("Réglages avancés"):
        conf = st.slider("Confiance minimale", 0.10, 0.90, 0.30, 0.05)
        seuil = st.slider("Vitesse maximale d'un piéton", 1.0, 5.0, 2.5, 0.1,
                          help="En hauteurs de corps par seconde. Au-delà, une personne est comptée en deux-roues.")

if orientation == "Horizontale":
    ligne = (debut_l, position, fin_l, position)
else:
    ligne = (position, debut_l, position, fin_l)

# ================================================================= page principale
st.title("Comptage de personnes et de véhicules")
st.caption("Démo ZakiCortex — vision par ordinateur. Tout est calculé sur cet ordinateur, sans internet. "
           "Aucune reconnaissance faciale.")

onglet_video, onglet_global = st.tabs(["Analyser une vidéo", "Tableau de toutes les vidéos"])

with onglet_video:
    if video is None:
        st.info("Choisis ou dépose une vidéo dans le panneau de gauche.")
    else:
        image = cp.premiere_image(video)
        if image is None:
            st.error("Impossible de lire cette vidéo.")
        else:
            gauche, droite = st.columns([3, 2])
            with gauche:
                st.subheader("Aperçu de la ligne")
                st.image(cv2.cvtColor(cp.apercu_ligne(image, ligne), cv2.COLOR_BGR2RGB),
                         caption="Place la ligne en travers du passage (route, trottoir, entrée).")
            with droite:
                fps, largeur, hauteur, total = cp.infos_video(video)
                st.subheader(video.name)
                st.write(f"{largeur} × {hauteur} pixels — {total} images — {total / fps:.0f} secondes")
                st.write(f"Modèle : **{nom_modele}** — début : **{heure_debut.strftime('%H:%M')}**")
                lancer = st.button("Lancer le comptage", type="primary", disabled=(debut_l >= fin_l))
                if debut_l >= fin_l:
                    st.warning("La longueur de la ligne est nulle : écarte les deux curseurs.")

            if lancer:
                barre = st.progress(0.0, text="Analyse en cours…")

                def maj(n, tot):
                    barre.progress(min(n / max(tot, 1), 1.0), text=f"Analyse : image {n} / {tot}")

                try:
                    st.session_state["resultat"] = cp.analyser(
                        video, charger_modele(MODELES[nom_modele]), ligne=ligne, debut=heure_debut,
                        conf=conf, seuil_vitesse=seuil, inverser=inverser,
                        dossier=DOSSIER_RESULTATS, progression=maj)
                    barre.progress(1.0, text="Analyse terminée")
                except ValueError as erreur:
                    barre.empty()
                    st.error(str(erreur))

        res = st.session_state.get("resultat")
        if res is not None and res["video_source"] == str(video):
            st.divider()
            st.subheader("Résultats")
            afficher_compteurs(res["compteurs"])
            st.caption(f"{res['conducteurs']} conducteurs ignorés (assis sur un deux-roues), "
                       f"{res['rapides']} personnes rapides comptées en deux-roues.")

            st.video(str(res["chemin_video"]))
            if not res["video_lisible_navigateur"]:
                st.warning("ffmpeg n'a pas pu convertir la vidéo : télécharge-la pour la voir avec VLC.")

            st.subheader("Tableau par tranche horaire")
            tableau = afficher_tableau(res["evenements"], cle="video")

            c1, c2, c3 = st.columns(3)
            c1.download_button("Télécharger les passages (CSV)", Path(res["chemin_csv"]).read_bytes(),
                               file_name=Path(res["chemin_csv"]).name, mime="text/csv")
            if tableau is not None:
                c2.download_button("Télécharger le tableau (CSV)", tableau.to_csv().encode("utf-8"),
                                   file_name=f"{video.stem}_tableau.csv", mime="text/csv")
            c3.download_button("Télécharger la vidéo annotée", Path(res["chemin_video"]).read_bytes(),
                               file_name=Path(res["chemin_video"]).name, mime="video/mp4")

with onglet_global:
    st.subheader("Toutes les vidéos analysées")
    tous = cp.charger_tous_les_passages(DOSSIER_RESULTATS)
    if tous.empty:
        st.info("Aucune vidéo analysée pour l'instant.")
    else:
        resume = (tous.groupby("video").agg(passages=("id", "size"), premiere_heure=("heure", "min"))
                  .rename(columns={"passages": "Passages", "premiere_heure": "Début"}))
        st.dataframe(resume)
        afficher_tableau(tous, cle="global")
