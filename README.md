# Comptage de personnes et de véhicules — ZakiCortex

> Démo de vision par ordinateur : à partir d'une vidéo de rue ou d'entrée de magasin, le système **détecte, suit et compte** les piétons, les deux-roues et les véhicules qui traversent une ligne, puis produit un **tableau par heure**. Tout fonctionne **sur l'ordinateur, sans internet**, et **sans reconnaissance faciale**.

![Capture de l'application](docs/capture_app.png)

*English summary at the end of this page.*

---

## Ce que fait le projet

- **Détecte** les personnes, motos, vélos, voitures, bus et camions sur chaque image (YOLO11 pré-entraîné).
- **Suit** chaque objet d'une image à l'autre et lui donne un numéro (ID).
- **Compte** un objet seulement quand il **traverse une ligne de passage**, et note le **sens** (entrée ou sortie).
- **Ne confond pas** un conducteur de moto avec un piéton :
  - une personne assise sur un deux-roues détecté est ignorée (c'est le deux-roues qui est compté) ;
  - une personne qui va trop vite pour marcher est comptée comme deux-roues (cas fréquent quand la moto est cachée par son conducteur).
- **Regroupe** les catégories de façon simple et robuste : **piétons**, **deux-roues**, **véhicules**.
- **Horodate** chaque passage et produit un **tableau par tranche horaire** (1 h, 15 min ou 1 min), exportable en CSV pour Excel.
- **Interface web locale** (Streamlit) : on choisit ou dépose une vidéo, on place la ligne avec un aperçu en direct, on lance, on télécharge les résultats.

## Pourquoi c'est utile au Tchad

| Pour qui | Question à laquelle on répond |
|---|---|
| Commerces, supermarchés | Combien de clients entrent, et à quelle heure ? |
| Mairies, urbanisme | Combien de motos, voitures et piétons passent sur cette route ? |
| Transport, sécurité | Quelles sont les heures de pointe d'un carrefour ? |

Points pensés pour le contexte local :
- **Pas besoin d'internet** une fois installé : les vidéos ne quittent jamais l'ordinateur.
- **Les motos comptent** : beaucoup de deux-roues à N'Djamena, d'où le traitement spécial des conducteurs.
- **Respect de la vie privée** : aucune reconnaissance faciale, aucun visage enregistré.

## Résultats sur les vidéos de test

Mesurés sur un ordinateur portable **sans carte graphique** (processeur seul), vidéos en 1280×720 :

| Vidéo | Scène | Modèle | Résultat | Vitesse |
|---|---|---|---|---|
| rue01 | Rue commerçante, motos, voitures, bus | yolo11n | 5 passages (piéton, moto, véhicules) | ~20 images/s |
| rue03 | Trottoir très fréquenté | yolo11n | 51 piétons (33 entrées, 18 sorties) | ~20 images/s |
| rue09 | Carrefour plein de motos | yolo11s | 12 deux-roues, 11 véhicules, 1 piéton | ~14 images/s |

Sur rue09, le traitement des conducteurs fait passer les « piétons » de **4 à 1** : les motocyclistes ne sont plus comptés comme des piétons.

## Installation (Ubuntu)

```bash
git clone https://github.com/MOURRAADOUMMOURRA/comptage-vision.git
cd comptage-vision
sudo apt install -y python3-venv ffmpeg
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Les modèles `yolo11n.pt` et `yolo11s.pt` se téléchargent automatiquement au premier lancement (environ 6 Mo et 19 Mo). Ensuite, plus besoin d'internet.

## Utilisation

### Application web (recommandé)

```bash
streamlit run app.py
```

Puis ouvrir http://localhost:8501 :
1. choisir une vidéo du dossier `videos/` ou en déposer une ;
2. placer la ligne de passage (aperçu en direct) ;
3. indiquer l'heure de début de la vidéo et choisir le modèle ;
4. lancer le comptage : vidéo annotée, compteurs, tableau par heure, téléchargements CSV.

### En ligne de commande

```bash
# Comptage d'une vidéo (résultats dans resultats/)
python jour4_comptage.py videos/rue09.mp4 --ligne 0,0.55,1,0.55 --debut 12:30 --modele yolo11s.pt

# Tableau par heure de toutes les vidéos analysées
python jour5_tableau.py            # tranches d'une heure
python jour5_tableau.py --pas 15   # tranches de 15 minutes
```

La ligne se donne en fractions de l'image : `x1,y1,x2,y2` entre 0 et 1 (`0,0.5,1,0.5` = ligne horizontale au milieu).

## Comment ça marche

```
vidéo ──► YOLO11 (détection) ──► suivi des objets (ID) ──► règles métier ──► passages horodatés ──► tableau par heure
                                                            • conducteur sur deux-roues ignoré
                                                            • personne rapide = deux-roues
                                                            • catégorie majoritaire par objet
                                                            • changement de côté de la ligne = passage
```

- **Passage de ligne** : pour chaque objet, on regarde de quel côté de la ligne se trouve son centre à l'image précédente et à l'image actuelle. S'il a changé de côté, il a traversé.
- **Vitesse** : mesurée en « hauteurs de corps par seconde » sur environ 1/3 de seconde. Un piéton fait environ 1, une moto 4 à 6. Cette mesure ne dépend ni de la distance ni de l'angle de la caméra.

## Structure du projet

```
comptage-vision/
├── app.py               # interface web (Streamlit)
├── comptage.py          # moteur : détection, suivi, comptage, tableau
├── jour4_comptage.py    # comptage en ligne de commande
├── jour5_tableau.py     # tableau par heure en ligne de commande
├── preparer_videos.sh   # réduit les vidéos (1280x720, 30 images/s) + aperçus
├── requirements.txt
├── videos/              # vos vidéos (non versionnées)
└── resultats/           # vidéos annotées, passages CSV, tableaux (non versionnés)
```

## Limites connues et version 2

- **Caméra fixe obligatoire** : une vidéo de drone ou filmée à la main fausse le comptage.
- **Vue du dessus** : le modèle pré-entraîné reconnaît mal les véhicules vus exactement d'en haut.
- **Motos vues de dos** : souvent cachées par leur conducteur ; la règle de vitesse compense en partie.
- **Classes manquantes** : le modèle ne connaît pas les **kekes** (tricycles) ni les motos très chargées.

**Version 2 prévue** : affiner (fine-tuning) YOLO11 sur 300 à 500 images de rues tchadiennes annotées par nos soins (classes : piéton, moto avec conducteur, keke, voiture, camion), et accepter un flux de caméra en direct.

## Licences et crédits

- Détection : [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), sous licence **AGPL-3.0**. Une utilisation commerciale fermée nécessite de respecter l'AGPL ou d'obtenir une licence Ultralytics Enterprise.
- Vidéos de test : [Pexels](https://www.pexels.com) (licence Pexels) et [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos). Les vidéos ne sont pas incluses dans ce dépôt.

## Auteur

**Mourra Adoum Mourra** — [ZakiCortex](https://getfikratech.com), N'Djamena, Tchad.
L'intelligence artificielle pensée pour le Tchad.

---

## English summary

**People and vehicle counting — ZakiCortex.** A computer-vision demo that detects, tracks and counts pedestrians, two-wheelers and vehicles crossing a virtual line in a street or shop-entrance video, then builds an hourly table. It runs **fully offline on a laptop CPU** (~20 frames/s at 720p) with **no face recognition**.

Key points: pre-trained YOLO11 + multi-object tracking; line-crossing counting with direction; riders are not counted as pedestrians (rider-on-two-wheeler rule + speed rule measured in body-heights per second); timestamped events and hourly CSV export; local Streamlit web app. Planned v2: fine-tuning on annotated Chadian street images (keke tricycles, loaded motorbikes) and live camera input.

Run it: `pip install -r requirements.txt` then `streamlit run app.py`.
