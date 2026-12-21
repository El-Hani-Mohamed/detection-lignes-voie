# Lane Detection with Filtering, Thresholding and Hough Transform

**Projet 41 — Détection des lignes de voie par filtrage, seuillage et transformée de Hough**

Module: FPGA, VHDL et Traitement de Signal Numérique — Master 2 IISE, Université Ibn Zohr
Binôme: **El Hani Mohamed, Kabbaj Yassine** — Encadrant: Pr. Abdelhafid El Farnane

A classical computer-vision pipeline that detects lane lines, estimates the
lane centre and the lateral deviation, and outputs a steering correction
direction. It is the vision building block behind an ADAS-style autonomous
rover (ESP32-CAM for vision, STM32 for real-time control).

## Pipeline

Grayscale → Gaussian filter 5×5 → Canny edges (50/150) → trapezoidal region
of interest → probabilistic Hough transform (`HoughLinesP`) → left/right
separation by slope with centre-line rejection → line fitting → lane-centre
deviation and correction direction.

![Pipeline steps](figures/fig_etapes_pipeline.png)

## Results

Validated on 6 labelled synthetic scenes (960×540, known ground truth):
correct correction direction on **6/6 scenes**, maximum centre error
**17 px (1.8% of image width)**. Synthetic scenes are used because no
homogeneous public series was available in time; the code also accepts a
real road image (see below).

![Results on the 6 scenes](figures/fig_resultats_6_scenes.png)

Quantitative results: [`figures/resultats.csv`](figures/resultats.csv)

## Run it

```bash
pip install opencv-python-headless numpy matplotlib

# Reproduce the validation scenes, figures and results
python detection_lignes_voie.py --sortie figures

# Process a real road image
python detection_lignes_voie.py --image ma_route.jpg
```

The real-image mode prints the detected segments, slopes, centre deviation
and correction direction, and saves the annotated image to
`figures/resultat_image_reelle.png`.

## Contents

- `detection_lignes_voie.py` — commented Python code (OpenCV)
- `figures/` — pipeline steps, 6-scene results, `resultats.csv`
