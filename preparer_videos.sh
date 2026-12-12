#!/usr/bin/env bash
# preparer_videos.sh — Prépare les vidéos Pexels pour le projet comptage-vision
# Pour chaque vidéo des Téléchargements dont le nom commence par un chiffre (format Pexels) :
#   - réduit la taille : 1280x720 (vidéo horizontale) ou 720x1280 (vidéo verticale)
#   - passe à 30 images/s maximum et enlève le son
#   - l'enregistre dans videos/rue01.mp4, videos/rue02.mp4, ...
#   - crée une image d'aperçu dans apercus/rue01.jpg, ... pour choisir où placer la ligne
# Les originaux dans Téléchargements ne sont PAS modifiés. Fonctionne sans internet.
#
# Utilisation (depuis le dossier comptage-vision) :  bash preparer_videos.sh

set -u
SOURCE="$HOME/Téléchargements"
mkdir -p videos apercus
: > correspondance.txt

i=1
for f in "$SOURCE"/[0-9]*.mp4; do
  [ -e "$f" ] || { echo "Aucune vidéo Pexels trouvée dans $SOURCE"; exit 1; }
  nom=$(printf "rue%02d" "$i")

  if [ -s "videos/$nom.mp4" ]; then
    echo "[DÉJÀ LÀ] videos/$nom.mp4"
  else
    echo "[CONVERSION] $(basename "$f") -> videos/$nom.mp4 (peut prendre 1 à 2 minutes)"
    ffmpeg -loglevel error -y -i "$f" \
      -vf "scale=1280:1280:force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30" \
      -c:v libx264 -preset veryfast -crf 23 -an "videos/$nom.mp4" \
      || { echo "   [ÉCHEC] $(basename "$f")"; i=$((i + 1)); continue; }
  fi

  ffmpeg -loglevel error -y -i "videos/$nom.mp4" -frames:v 1 "apercus/$nom.jpg"
  taille=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 "videos/$nom.mp4")
  echo "$nom.mp4  $taille  <- $(basename "$f")" >> correspondance.txt
  i=$((i + 1))
done

echo
echo "=== TERMINÉ ==="
cat correspondance.txt
echo
echo "Aperçus à envoyer à Claude : dossier apercus/"
