#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Projet 41 - Détection des lignes de voie par filtrage, seuillage et transformée de Hough
Module : FPGA, VHDL et Traitement de Signal Numérique - Master 2 IISE
Binôme : El Hani Mohamed, Kabbaj Yassine

Chaîne de traitement :
  image couleur -> niveaux de gris -> filtrage gaussien (passe-bas)
  -> détection de contours de Canny (gradient + seuillage à hystérésis)
  -> région d'intérêt (ROI) trapézoïdale
  -> transformée de Hough probabiliste (HoughLinesP)
  -> séparation gauche/droite par le signe de la pente
  -> ajustement moyen des deux lignes de voie
  -> centre de voie, écart du véhicule et correction de direction estimée

Données de validation : images synthétiques générées par ce script
(voir generer_scene). Elles ne sont PAS des captures caméra réelles ;
elles servent à valider la chaîne avec une vérité terrain connue.
Le pipeline lui-même accepte n'importe quelle image réelle :
    python detection_lignes_voie.py --image ma_route.jpg
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

# ---------------------------------------------------------------- paramètres
PARAMS = dict(
    # Noyau gaussien 5x5, sigma déduit par OpenCV (~1,1) : atténue le bruit
    # haute fréquence sans effacer les contours du marquage (quelques pixels).
    noyau_gaussien=(5, 5),
    # Seuils Canny : rapport ~1:3, valeurs classiques pour un marquage clair
    # sur asphalte sombre. L'hystérésis relie les contours faibles aux forts.
    canny_bas=50,
    canny_haut=150,
    # Hough : rho = 1 px, theta = 1 degré, seuil = votes minimum.
    hough_rho=1,
    hough_theta=np.pi / 180,
    hough_seuil=50,
    hough_longueur_min=60,   # segments plus courts = bruit / texture
    hough_ecart_max=30,      # relie les pointillés d'une même ligne
    pente_min=0.35,          # rejette les segments quasi horizontaux
)


# ------------------------------------------------- génération de scènes test
def generer_scene(nom, decalage=0, courbure=0.0, bruit=0.0, ombre=False,
                  contraste=1.0, graine=0):
    """Génère une image de route synthétique 960x540, vue conducteur.

    Retourne (image BGR, vérité terrain) où la vérité terrain donne
    l'abscisse du centre de la voie en bas de l'image (y = H).
    """
    rng = np.random.default_rng(graine)
    H, W = 540, 960
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # Ciel (dégradé) et bas-côtés
    for y in range(H):
        t = y / H
        img[y, :] = (int(180 - 60 * t), int(150 - 40 * t), int(110 - 20 * t))
    horizon = int(H * 0.42)
    # Route : trapèze en perspective, centre décalé de `decalage` px en bas
    cx_bas = W // 2 + decalage
    cx_haut = W // 2 + int(decalage * 0.25 + courbure * 120)
    demi_bas, demi_haut = 360, 70

    def point_voie(fraction, cote):
        """Point du bord de voie : fraction 0 = bas, 1 = horizon."""
        y = int(H - fraction * (H - horizon))
        cx = cx_bas + (cx_haut - cx_bas) * fraction \
            + courbure * 160 * fraction ** 2
        demi = demi_bas + (demi_haut - demi_bas) * fraction
        return int(cx + cote * demi * 0.82), y

    # Asphalte suivant la même courbure que les marquages
    bord_g = [point_voie(f / 20, -1.22) for f in range(21)]
    bord_d = [point_voie(f / 20, 1.22) for f in range(20, -1, -1)]
    route = np.array([bord_g + bord_d], dtype=np.int32)
    cv2.fillPoly(img, route, (55, 55, 58))          # asphalte
    # Texture de l'asphalte
    texture = rng.normal(0, 7, (H, W, 1))
    img = np.clip(img.astype(float) + texture, 0, 255).astype(np.uint8)

    blanc = tuple(int(c * contraste) for c in (240, 240, 240))
    jaune = tuple(int(c * contraste) for c in (40, 200, 240))
    for cote, couleur in ((-1, blanc), (1, blanc)):
        pts = np.array([point_voie(f / 40, cote) for f in range(41)],
                       dtype=np.int32)
        for i in range(len(pts) - 1):
            ep = max(2, int(14 * (1 - i / 45)))
            cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), couleur, ep)
    # Ligne centrale pointillée jaune
    for f0 in np.arange(0, 1, 0.14):
        p1, p2 = point_voie(f0, 0), point_voie(min(f0 + 0.07, 1), 0)
        cv2.line(img, p1, p2, jaune, max(2, int(10 * (1 - f0))))
    if ombre:  # ombre portée diagonale sur la moitié gauche de la route
        ombre_poly = np.array([[(0, H), (int(W * 0.55), horizon),
                                (int(W * 0.75), horizon), (int(W * 0.45), H)]],
                              dtype=np.int32)
        voile = img.copy()
        cv2.fillPoly(voile, ombre_poly, (20, 20, 25))
        img = cv2.addWeighted(img, 0.55, voile, 0.45, 0)
    if bruit > 0:
        img = np.clip(img.astype(float) + rng.normal(0, bruit, img.shape),
                      0, 255).astype(np.uint8)
    verite = {"scene": nom, "centre_reel_bas_px": int(cx_bas),
              "ecart_reel_px": int(cx_bas - W // 2)}
    return img, verite


SCENES = [
    dict(nom="1_droite_centree", graine=1),
    dict(nom="2_decalee_gauche", decalage=-110, graine=2),
    dict(nom="3_decalee_droite", decalage=110, graine=3),
    dict(nom="4_virage", courbure=0.6, graine=4),
    dict(nom="5_bruit_ombre", bruit=18, ombre=True, graine=5),
    dict(nom="6_marquage_faible", contraste=0.42, bruit=26, graine=6),
]


# ------------------------------------------------------------------ pipeline
def region_interet(contours):
    """Masque trapézoïdal : on ne garde que la zone de route plausible."""
    H, W = contours.shape
    polygone = np.array([[(int(W * 0.06), H), (int(W * 0.42), int(H * 0.46)),
                          (int(W * 0.58), int(H * 0.46)), (int(W * 0.94), H)]],
                        dtype=np.int32)
    masque = np.zeros_like(contours)
    cv2.fillPoly(masque, polygone, 255)
    return cv2.bitwise_and(contours, masque), polygone


def ajuster_ligne(segments, y_bas, y_haut):
    """Ajuste une droite x = a*y + b sur les extrémités des segments.

    L'ajustement en x(y) est adapté aux lignes de voie quasi verticales
    en perspective (pente dy/dx forte, dx/dy faible et stable).
    """
    if not segments:
        return None
    pts = np.array([[x1, y1] for x1, y1, x2, y2 in segments] +
                   [[x2, y2] for x1, y1, x2, y2 in segments], dtype=float)
    a, b = np.polyfit(pts[:, 1], pts[:, 0], 1)
    return (int(a * y_bas + b), y_bas, int(a * y_haut + b), y_haut), float(1 / a) if a != 0 else float("inf")


def detecter(image, params=PARAMS):
    """Exécute la chaîne complète. Retourne (résultats, étapes intermédiaires)."""
    H, W = image.shape[:2]
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flou = cv2.GaussianBlur(gris, params["noyau_gaussien"], 0)
    contours = cv2.Canny(flou, params["canny_bas"], params["canny_haut"])
    roi, polygone = region_interet(contours)
    segments = cv2.HoughLinesP(
        roi, params["hough_rho"], params["hough_theta"],
        threshold=params["hough_seuil"],
        minLineLength=params["hough_longueur_min"],
        maxLineGap=params["hough_ecart_max"])
    segments = [] if segments is None else [tuple(s[0]) for s in segments]

    gauche, droite = [], []
    for x1, y1, x2, y2 in segments:
        if x2 == x1:
            continue
        pente = (y2 - y1) / (x2 - x1)
        if abs(pente) < params["pente_min"]:
            continue  # quasi horizontal : ombre, joint, texture
        # En image, la ligne de gauche monte vers la droite (pente < 0)
        (gauche if pente < 0 else droite).append((x1, y1, x2, y2))

    def garder_externes(segs, cote):
        """Écarte la ligne centrale pointillée.

        On extrapole chaque segment en bas de l'image (x à y=H) et on ne
        garde que le groupe le plus externe : à gauche les plus petites
        abscisses, à droite les plus grandes. Sans cela, les pointillés
        centraux tirent l'ajustement vers le centre et biaisent l'écart.
        """
        if len(segs) <= 2:
            return segs
        x_bas = []
        for x1, y1, x2, y2 in segs:
            a = (x2 - x1) / (y2 - y1) if y2 != y1 else 0.0
            x_bas.append(x1 + a * (H - y1))
        x_bas = np.array(x_bas)
        reference = np.percentile(x_bas, 15 if cote < 0 else 85)
        gardes = [s for s, xb in zip(segs, x_bas)
                  if (xb <= reference + 110 if cote < 0
                      else xb >= reference - 110)]
        return gardes or segs

    gauche = garder_externes(gauche, -1)
    droite = garder_externes(droite, 1)

    y_bas, y_haut = H, int(H * 0.48)
    ligne_g = ajuster_ligne(gauche, y_bas, y_haut)
    ligne_d = ajuster_ligne(droite, y_bas, y_haut)

    resultat = {"segments_hough": len(segments),
                "segments_gauche": len(gauche), "segments_droite": len(droite),
                "pente_gauche": None, "pente_droite": None,
                "centre_estime_bas_px": None, "ecart_estime_px": None,
                "direction": "indéterminée"}
    superposition = image.copy()
    cv2.polylines(superposition, polygone, True, (255, 180, 0), 2)
    for seg in segments:
        cv2.line(superposition, seg[:2], seg[2:], (0, 180, 255), 1)
    if ligne_g and ligne_d:
        (gx1, gy1, gx2, gy2), resultat["pente_gauche"] = ligne_g
        (dx1, dy1, dx2, dy2), resultat["pente_droite"] = ligne_d
        cv2.line(superposition, (gx1, gy1), (gx2, gy2), (0, 0, 255), 6)
        cv2.line(superposition, (dx1, dy1), (dx2, dy2), (0, 0, 255), 6)
        centre = (gx1 + dx1) // 2
        ecart = centre - W // 2
        resultat["centre_estime_bas_px"] = int(centre)
        resultat["ecart_estime_px"] = int(ecart)
        # Correction : si le centre de voie est à gauche, braquer à gauche.
        resultat["direction"] = ("gauche" if ecart < -25 else
                                 "droite" if ecart > 25 else "tout droit")
        cv2.circle(superposition, (centre, H - 18), 10, (0, 255, 0), -1)
        cv2.circle(superposition, (W // 2, H - 18), 10, (255, 0, 255), -1)
        cv2.putText(superposition,
                    f"ecart centre voie = {ecart:+d} px -> {resultat['direction']}",
                    (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    etapes = dict(originale=image, gris=gris, flou=flou, contours=contours,
                  roi=roi, superposition=superposition)
    return resultat, etapes


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", help="image réelle à traiter (optionnel)")
    ap.add_argument("--sortie", default="figures", help="dossier des figures")
    args = ap.parse_args()
    os.makedirs(args.sortie, exist_ok=True)

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise SystemExit(f"Image illisible : {args.image}")
        resultat, etapes = detecter(image)
        cv2.imwrite(os.path.join(args.sortie, "resultat_image_reelle.png"),
                    etapes["superposition"])
        print(json.dumps(resultat, indent=2, ensure_ascii=False))
        return

    lignes_csv, toutes = [], {}
    for scene in SCENES:
        image, verite = generer_scene(**scene)
        resultat, etapes = detecter(image)
        toutes[scene["nom"]] = (etapes, resultat, verite)
        erreur = (None if resultat["ecart_estime_px"] is None else
                  resultat["ecart_estime_px"] - verite["ecart_reel_px"])
        lignes_csv.append({**verite, **resultat, "erreur_ecart_px": erreur})
        cv2.imwrite(os.path.join(args.sortie, f"{scene['nom']}_originale.png"),
                    etapes["originale"])
        cv2.imwrite(os.path.join(args.sortie, f"{scene['nom']}_resultat.png"),
                    etapes["superposition"])
        print(scene["nom"], resultat, "vérité:", verite, "erreur:", erreur)

    with open(os.path.join(args.sortie, "resultats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes_csv[0].keys()))
        w.writeheader()
        w.writerows(lignes_csv)
    with open(os.path.join(args.sortie, "resultats.json"), "w") as f:
        json.dump(lignes_csv, f, indent=2, ensure_ascii=False)

    # Figure des étapes sur la scène 1
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    etapes, _, _ = toutes["1_droite_centree"]
    titres = [("originale", "a) Image originale (synthétique)"),
              ("gris", "b) Niveaux de gris"),
              ("flou", "c) Filtrage gaussien 5x5"),
              ("contours", "d) Contours de Canny (50/150)"),
              ("roi", "e) Région d'intérêt"),
              ("superposition", "f) Hough + lignes ajustées")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, (cle, titre) in zip(axes.ravel(), titres):
        im = etapes[cle]
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im,
                  cmap=None if im.ndim == 3 else "gray")
        ax.set_title(titre, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.sortie, "fig_etapes_pipeline.png"), dpi=160)
    plt.close(fig)

    # Planche des 6 résultats
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, scene in zip(axes.ravel(), SCENES):
        etapes, resultat, verite = toutes[scene["nom"]]
        ax.imshow(cv2.cvtColor(etapes["superposition"], cv2.COLOR_BGR2RGB))
        ax.set_title(f"{scene['nom']} — écart estimé "
                     f"{resultat['ecart_estime_px']} px "
                     f"(réel {verite['ecart_reel_px']} px)", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.sortie, "fig_resultats_6_scenes.png"), dpi=160)
    plt.close(fig)

    # Sensibilité : seuils Canny et seuil de Hough sur la scène bruit+ombre
    image, _ = generer_scene(**SCENES[4])
    sensibilite = []
    for bas, haut in [(30, 90), (50, 150), (80, 240), (120, 360)]:
        p = dict(PARAMS, canny_bas=bas, canny_haut=haut)
        r, _ = detecter(image, p)
        sensibilite.append((f"Canny {bas}/{haut}", r["segments_hough"],
                            r["ecart_estime_px"]))
    for seuil in [30, 50, 80, 120]:
        p = dict(PARAMS, hough_seuil=seuil)
        r, _ = detecter(image, p)
        sensibilite.append((f"Hough seuil {seuil}", r["segments_hough"],
                            r["ecart_estime_px"]))
    with open(os.path.join(args.sortie, "sensibilite.json"), "w") as f:
        json.dump(sensibilite, f, indent=2, ensure_ascii=False)
    print("Sensibilité:", sensibilite)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar([s[0] for s in sensibilite], [s[1] for s in sensibilite],
           color="#2471a3")
    ax.set_ylabel("Segments de Hough détectés")
    ax.set_title("Sensibilité aux paramètres — scène 5 (bruit + ombre)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.sortie, "fig_sensibilite.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
