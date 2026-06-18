"""
=======================================================================
 TEXTILE DEFECT DETECTION — detection_notification.py
 VERSION INDUSTRIELLE v4.0 — PRODUCTION READY
=======================================================================
... (même entête)
=======================================================================
"""

import requests
import time
import os
import math
import numpy as np
import cv2
import RPi.GPIO as GPIO
import threading
from picamera2 import Picamera2
from picamera2.devices.imx500 import IMX500


# ════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════
BACKEND_URL  = "http://172.16.0.38:8080"
EMAIL        = "safachabchoub098@gmail.com"
PASSWORD     = "Admin123+"
MODEL_PATH   = "/home/raspberry/finetune_v2/network.rpk"
LABELS_PATH  = "/home/raspberry/labels.txt"

THRESHOLD    = 0.25

# ── GPIO TOUR DE SIGNALISATION ──────────────────────────────────────
PIN_VERT   = 17   # Lampe verte  → OK (aucun défaut)
PIN_JAUNE  = 27   # Lampe jaune  → Défaut mineur (1-2 pts)
PIN_ROUGE  = 22   # Lampe rouge  → Défaut critique (3-4 pts) + TROU
PIN_BUZZER = 23   # Buzzer intégré à la tour
# ────────────────────────────────────────────────────────────────────

INTERVAL_MEME_DEFAUT  = 3.0
INTERVAL_AUTRE_DEFAUT = 0.5

CLASSES_DEFAULT = ['dechirure', 'file_tire', 'tache', 'trou']

COULEURS = {
    'dechirure': (0,   0,   255),
    'file_tire': (0,   165, 255),
    'tache':     (0,   255, 255),
    'trou':      (255, 0,   255),
}
COULEUR_DEFAULT = (255, 255, 255)

ZONE_REELLE_CM = 30.0
CM_PAR_INCH    = 2.54
CM_PAR_PIXEL   = ZONE_REELLE_CM / 640.0
MODEL_W        = 640
MODEL_H        = 640

CAMERA_MATRIX = None
DIST_COEFFS   = None

LONGUEUR_MIN_CM = 0.2
LONGUEUR_MAX_CM = 50.0
VARIANCE_TEXTURE_SEUIL = 350.0
DEFAUTS_LINEAIRES   = {'dechirure', 'file_tire'}
DEFAUTS_SURFACIQUES = {'tache', 'trou'}

SEUIL_1PT_CM = 7.62
SEUIL_2PT_CM = 15.24
SEUIL_3PT_CM = 22.86

SEUIL_GRADE_A = 20.0
SEUIL_GRADE_B = 28.0
SEUIL_GRADE_C = 40.0

# ════════════════════════════════════════════════════════════════════
#  GLOBAUX
# ════════════════════════════════════════════════════════════════════
imx500             = None
picam2             = None
labels             = []
last_metadata      = None
token              = None
tour_initialisee   = False
current_session_id = None
session_lock       = threading.Lock()

dernier_label_envoye = None
dernier_temps_envoye = 0.0

tour_lock              = threading.Lock()
tour_thread_actif      = False
tour_etat_actuel       = None   # 'vert' | 'jaune' | 'rouge' | None


# ════════════════════════════════════════════════════════════════════
#  MODULE 0 : DÉMÉRIT POINT
# ════════════════════════════════════════════════════════════════════

def calculer_demerit(label, longueur_cm):
    lbl = label.lower() if label else ''
    if lbl == 'trou':
        return 4, "TROU — 4 pts auto (toute taille)", "REFUSE"
    if longueur_cm <= SEUIL_1PT_CM:
        return 1, f"Mineur <= 7.62cm (3\")  [{longueur_cm:.2f}cm]", "ACCEPTE"
    elif longueur_cm <= SEUIL_2PT_CM:
        return 2, f"Moyen 7.63-15.24cm (3\"-6\")  [{longueur_cm:.2f}cm]", "ACCEPTE"
    elif longueur_cm <= SEUIL_3PT_CM:
        return 3, f"Important 15.25-22.86cm (6\"-9\")  [{longueur_cm:.2f}cm]", "ATTENTION"
    else:
        return 4, f"CRITIQUE > 22.86cm (9\")  [{longueur_cm:.2f}cm]", "REFUSE"


def message_qualite(demerit):
    msgs = {
        1: "Defaut mineur ≤ 7.62cm (3\")",
        2: "Defaut moyen 7.63-15.24cm (3\"-6\")",
        3: "Defaut important 15.25-22.86cm (6\"-9\")",
        4: "Defaut CRITIQUE > 22.86cm (9\") ou trou",
    }
    return msgs.get(demerit, "Inconnu")


def calculer_score_100m(defauts_list, longueur_tissu_m):
    if longueur_tissu_m <= 0:
        return 0.0, 'N/A', 'Longueur tissu non definie'
    total = sum(d.get('demerit', 0) for d in defauts_list)
    score = (total / longueur_tissu_m) * 100.0
    if score <= SEUIL_GRADE_A:
        return score, 'A', f'QUALITE EXPORT ({score:.1f} pts/100m)'
    elif score <= SEUIL_GRADE_B:
        return score, 'B', f'QUALITE STANDARD ({score:.1f} pts/100m)'
    elif score <= SEUIL_GRADE_C:
        return score, 'C', f'QUALITE LIMITE — RESERVE ({score:.1f} pts/100m)'
    else:
        return score, 'REJET', f'HORS NORME — LOT REFUSE ({score:.1f} pts/100m > 40)'


# ════════════════════════════════════════════════════════════════════
#  MODULE 1–5 : (identiques à v4.0 — non modifiés)
# ════════════════════════════════════════════════════════════════════

def corriger_distorsion(frame_bgr):
    if CAMERA_MATRIX is None or DIST_COEFFS is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    map1, map2 = cv2.initUndistortRectifyMap(
        CAMERA_MATRIX, DIST_COEFFS, None, CAMERA_MATRIX, (w, h), cv2.CV_16SC2)
    return cv2.remap(frame_bgr, map1, map2, cv2.INTER_LINEAR)

def detecter_type_tissu(roi_bgr):
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)
    var_a = float(np.var(a_ch.astype(np.float32)))
    var_b = float(np.var(b_ch.astype(np.float32)))
    variance = var_a + var_b
    return ('imprime' if variance > VARIANCE_TEXTURE_SEUIL else 'uni'), variance

def segmenter_roi_adaptatif(roi_bgr, label, type_tissu):
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    ksize = 5 if type_tissu == 'imprime' else 3
    if type_tissu == 'uni':
        mask = _segmenter_uni(l_ch, label, ksize)
    else:
        mask = _segmenter_imprime(l_ch, a_ch, b_ch, label, ksize)
    return _affiner_masque(mask, label)

def _segmenter_uni(l_ch, label, ksize):
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    l_eq   = clahe.apply(l_ch)
    l_blur = cv2.medianBlur(l_eq, ksize)
    if label in ('file_tire', 'dechirure'):
        k        = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gradient = cv2.morphologyEx(l_blur, cv2.MORPH_GRADIENT, k)
        _, mask  = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(l_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask

def _segmenter_imprime(l_ch, a_ch, b_ch, label, ksize):
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_blur = cv2.medianBlur(clahe.apply(l_ch), ksize)
    a_blur = cv2.medianBlur(clahe.apply(a_ch), ksize)
    b_blur = cv2.medianBlur(clahe.apply(b_ch), ksize)
    _, m_l = cv2.threshold(l_blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, m_a = cv2.threshold(a_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, m_b = cv2.threshold(b_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.bitwise_or(m_l, cv2.bitwise_or(m_a, m_b))

def _affiner_masque(mask, label):
    if label in ('dechirure', 'file_tire'):
        k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    else:
        k_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_c, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_o, iterations=1)
    return mask

def raffiner_grabcut(roi_bgr, mask_init):
    h, w = roi_bgr.shape[:2]
    if h < 20 or w < 20:
        return mask_init
    try:
        gc_mask = np.where(mask_init > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(roi_bgr, gc_mask, None, bgd, fgd, iterCount=5, mode=cv2.GC_INIT_WITH_MASK)
        mask_gc = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        ratio = float(np.sum(mask_gc > 0)) / (h * w)
        return mask_gc if 0.005 < ratio < 0.95 else mask_init
    except Exception:
        return mask_init

def _squelettiser(mask):
    bin8 = (mask > 0).astype(np.uint8) * 255
    try:
        skel = cv2.ximgproc.thinning(bin8, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        return (skel > 0).astype(np.uint8)
    except (AttributeError, cv2.error):
        pass
    try:
        from skimage.morphology import skeletonize
        return skeletonize(bin8 > 0).astype(np.uint8)
    except ImportError:
        pass
    return _zhang_suen_manuel((bin8 > 0).astype(np.uint8))

def _zhang_suen_manuel(img_bin):
    img = img_bin.copy().astype(np.uint8)
    changing = True
    while changing:
        changing = False
        for sub in range(2):
            rows, cols = np.where(img == 1)
            to_del = []
            for r, c in zip(rows, cols):
                if (r == 0 or r == img.shape[0]-1 or c == 0 or c == img.shape[1]-1):
                    continue
                p2=img[r-1,c]; p3=img[r-1,c+1]; p4=img[r,c+1]; p5=img[r+1,c+1]
                p6=img[r+1,c]; p7=img[r+1,c-1]; p8=img[r,c-1]; p9=img[r-1,c-1]
                nb = p2+p3+p4+p5+p6+p7+p8+p9
                tr = sum([(p2==0 and p3==1),(p3==0 and p4==1),(p4==0 and p5==1),
                          (p5==0 and p6==1),(p6==0 and p7==1),(p7==0 and p8==1),
                          (p8==0 and p9==1),(p9==0 and p2==1)])
                if not (2 <= nb <= 6 and tr == 1):
                    continue
                cond = ((p2*p4*p6==0) and (p4*p6*p8==0) if sub==0
                        else (p2*p4*p8==0) and (p2*p6*p8==0))
                if cond:
                    to_del.append((r, c))
            for r, c in to_del:
                img[r, c] = 0
                changing = True
    return img

def _longueur_euclidienne(skel):
    ys, xs = np.where(skel > 0)
    if len(xs) == 0: return 0.0
    if len(xs) == 1: return 1.0
    dirs = [(-1,-1,math.sqrt(2)),(-1,0,1.0),(-1,1,math.sqrt(2)),
            (0,-1,1.0),(0,1,1.0),(1,-1,math.sqrt(2)),(1,0,1.0),(1,1,math.sqrt(2))]
    H, W = skel.shape
    total = 0.0
    for y, x in zip(ys, xs):
        for dy, dx, d in dirs:
            ny, nx = y+dy, x+dx
            if 0 <= ny < H and 0 <= nx < W and skel[ny, nx] > 0:
                total += d
    return total / 2.0

def _composant_dominant(skel):
    skel8 = (skel > 0).astype(np.uint8)
    n, comps = cv2.connectedComponents(skel8, connectivity=8)
    if n <= 2: return skel
    best, best_len = skel8, 0.0
    for i in range(1, n):
        comp = (comps == i).astype(np.uint8)
        lng  = _longueur_euclidienne(comp)
        if lng > best_len:
            best_len, best = lng, comp
    return best

def _touche_bord_bbox(skel):
    if np.any(skel[0, :] > 0):  return True
    if np.any(skel[-1, :] > 0): return True
    if np.any(skel[:, 0] > 0):  return True
    if np.any(skel[:, -1] > 0): return True
    return False

def mesurer_fil_tire_complet(frame_bgr_complet, bbox, type_tissu):
    x1, y1, x2, y2 = bbox
    frame_h, frame_w = frame_bgr_complet.shape[:2]
    roi_local = frame_bgr_complet[y1:y2, x1:x2]
    if roi_local.size == 0:
        return None, None, "fil_tire_roi_vide"
    mask_local = segmenter_roi_adaptatif(roi_local, 'file_tire', type_tissu)
    mask_local = raffiner_grabcut(roi_local, mask_local)
    skel_local = _squelettiser(mask_local)
    skel_dom   = _composant_dominant(skel_local)
    touche_bord = _touche_bord_bbox(skel_dom)
    if not touche_bord:
        lng = _longueur_euclidienne(skel_dom)
        dist = cv2.distanceTransform(mask_local.astype(np.uint8), cv2.DIST_L2, 5)
        pts_y, pts_x = np.where(skel_dom > 0)
        lrg = 2.0 * float(np.median(dist[pts_y, pts_x])) if len(pts_y) > 0 else max(1.0, lng * 0.05)
        return lng, max(1.0, lrg), "squelette_fil_bbox_complet"
    marge_v = max(0, (y2 - y1) // 4)
    y_ext1  = max(0, y1 - marge_v)
    y_ext2  = min(frame_h, y2 + marge_v)
    roi_etendu = frame_bgr_complet[y_ext1:y_ext2, 0:frame_w]
    if roi_etendu.size == 0:
        lng = _longueur_euclidienne(skel_dom)
        return lng, 2.0, "squelette_fil_bbox_partiel"
    mask_ext  = segmenter_roi_adaptatif(roi_etendu, 'file_tire', type_tissu)
    mask_ext  = raffiner_grabcut(roi_etendu, mask_ext)
    skel_ext  = _squelettiser(mask_ext)
    skel_ext_dom = _composant_dominant(skel_ext)
    lng_ext = _longueur_euclidienne(skel_ext_dom)
    lng_loc = _longueur_euclidienne(skel_dom)
    longueur_px = max(lng_ext, lng_loc)
    dist = cv2.distanceTransform(mask_ext.astype(np.uint8), cv2.DIST_L2, 5)
    pts_y, pts_x = np.where(skel_ext_dom > 0)
    largeur_px = 2.0 * float(np.median(dist[pts_y, pts_x])) if len(pts_y) > 0 else 2.0
    return longueur_px, max(1.0, largeur_px), "squelette_fil_etendu_frame_complet"

def mesurer_lineaire_precis(mask):
    skel = _squelettiser(mask)
    if int(np.sum(skel > 0)) < 3: return None, None, None
    skel_dom = _composant_dominant(skel)
    if int(np.sum(skel_dom > 0)) < 3: return None, None, None
    longueur_px = _longueur_euclidienne(skel_dom)
    if longueur_px < 3.0: return None, None, None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    pts_y, pts_x = np.where(skel_dom > 0)
    if len(pts_y) > 0:
        largeur_px = 2.0 * float(np.median(dist[pts_y, pts_x]))
    else:
        largeur_px = max(1.0, longueur_px * 0.05)
    largeur_px = max(1.0, largeur_px)
    if largeur_px > longueur_px * 0.8:
        largeur_px = longueur_px * 0.15
    return longueur_px, largeur_px, "squelette_zhang_suen_grabcut"

def mesurer_surfacique_precis(mask, label):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, None, None
    cnt  = max(contours, key=cv2.contourArea)
    aire = cv2.contourArea(cnt)
    if aire < 16: return None, None, None
    if label == 'trou':
        diam = 2.0 * math.sqrt(aire / math.pi)
        if len(cnt) >= 5:
            el = cv2.fitEllipse(cnt)
            _, (MA, ma), _ = el
            grand = float(max(MA, ma)); petit = float(min(MA, ma))
            exc = (math.sqrt(1 - (petit/grand)**2) if grand > 0 else 0)
            if exc > 0.85:
                return grand, petit, "fitEllipse_trou_allonge"
        return diam, diam, "diametre_equivalent_trou"
    else:
        longueur_px = None; largeur_px = None
        if len(cnt) >= 5:
            el = cv2.fitEllipse(cnt)
            _, (MA, ma), _ = el
            lx = float(max(MA, ma)); lrg = float(min(MA, ma))
            aire_el = math.pi * (lx/2) * (lrg/2)
            if aire_el >= aire * 0.3:
                longueur_px = lx; largeur_px = lrg; methode = "fitEllipse_tache"
        if longueur_px is None:
            rect = cv2.minAreaRect(cnt)
            _, (rw, rh), _ = rect
            lx = float(max(rw, rh)); lrg = float(min(rw, rh))
            ratio = aire / (lx * lrg + 1e-6)
            if ratio < 0.35:
                lx = math.sqrt(aire); lrg = lx * 0.7; methode = "dim_caracteristique_tache"
            else:
                methode = "minAreaRect_tache"
            longueur_px = lx; largeur_px = lrg
        if longueur_px < 3.0: return None, None, None
        return longueur_px, max(1.0, largeur_px), methode

def mesurer_defaut_precis(frame_bgr, bbox, label):
    global CM_PAR_PIXEL
    x1, y1, x2, y2 = bbox
    frame_corrige   = corriger_distorsion(frame_bgr)
    roi             = frame_corrige[y1:y2, x1:x2]
    if roi.size == 0: return _bbox_fallback(bbox, "roi_vide")
    roi_h, roi_w = roi.shape[:2]
    if roi_w < 8 or roi_h < 8: return _bbox_fallback(bbox, "roi_trop_petit")
    type_tissu, var_chroma = detecter_type_tissu(roi)
    if label.lower() == 'file_tire':
        lng_px, lrg_px, methode = mesurer_fil_tire_complet(frame_corrige, bbox, type_tissu)
        if lng_px is not None and lng_px >= 3.0:
            return _convertir_et_valider(lng_px, lrg_px, methode, type_tissu, var_chroma, bbox, label)
    mask = segmenter_roi_adaptatif(roi, label, type_tissu)
    nb_blancs = int(np.sum(mask > 0))
    total_px  = roi_w * roi_h
    taux      = nb_blancs / total_px
    if taux < 0.003 or taux > 0.97:
        return _bbox_fallback(bbox, "masque_aberrant")
    mask_gc    = raffiner_grabcut(roi, mask)
    taux_gc    = float(np.sum(mask_gc > 0)) / total_px
    mask_final = mask_gc if 0.003 < taux_gc < 0.97 else mask
    lbl_lower  = label.lower()
    longueur_px = None; largeur_px = None; methode = "bbox_fallback"
    if lbl_lower in DEFAUTS_LINEAIRES:
        longueur_px, largeur_px, methode = mesurer_lineaire_precis(mask_final)
        if longueur_px is None:
            longueur_px, largeur_px, methode = mesurer_surfacique_precis(mask_final, 'tache')
            if methode: methode = "contour_fallback_" + lbl_lower
    elif lbl_lower in DEFAUTS_SURFACIQUES:
        longueur_px, largeur_px, methode = mesurer_surfacique_precis(mask_final, lbl_lower)
    if longueur_px is None or longueur_px < 2.0: return _bbox_fallback(bbox, "methode_echouee")
    if largeur_px is None or largeur_px < 0.5: largeur_px = max(1.0, longueur_px * 0.05)
    return _convertir_et_valider(longueur_px, largeur_px, methode, type_tissu, var_chroma, bbox, label)

def _convertir_et_valider(longueur_px, largeur_px, methode, type_tissu, var_chroma, bbox, label):
    longueur_cm = round(longueur_px * CM_PAR_PIXEL, 3)
    largeur_cm  = round(largeur_px  * CM_PAR_PIXEL, 3)
    if longueur_cm < LONGUEUR_MIN_CM or longueur_cm > LONGUEUR_MAX_CM:
        return _bbox_fallback(bbox, "hors_plage")
    longueur_in = round(longueur_cm / CM_PAR_INCH, 4)
    largeur_in  = round(largeur_cm  / CM_PAR_INCH, 4)
    return {
        'longueur_cm': longueur_cm, 'largeur_cm': largeur_cm,
        'longueur_inch': longueur_in, 'largeur_inch': largeur_in,
        'methode': methode, 'type_tissu': type_tissu,
    }

def _bbox_fallback(bbox, raison="bbox_fallback"):
    x1, y1, x2, y2 = bbox
    w_px = max(1, abs(x2-x1)); h_px = max(1, abs(y2-y1))
    ratio = max(w_px, h_px) / min(w_px, h_px)
    longueur_px = (math.sqrt(w_px**2+h_px**2) if ratio < 2.0 else float(max(w_px, h_px)))
    largeur_px  = float(min(w_px, h_px))
    longueur_cm = float(np.clip(round(longueur_px*CM_PAR_PIXEL,3), LONGUEUR_MIN_CM, LONGUEUR_MAX_CM))
    largeur_cm  = max(0.01, round(largeur_px*CM_PAR_PIXEL, 3))
    longueur_in = round(longueur_cm/CM_PAR_INCH, 4)
    largeur_in  = round(largeur_cm /CM_PAR_INCH, 4)
    return {
        'longueur_cm': longueur_cm, 'largeur_cm': largeur_cm,
        'longueur_inch': longueur_in, 'largeur_inch': largeur_in,
        'methode': raison, 'type_tissu': 'inconnu',
    }


# ════════════════════════════════════════════════════════════════════
#  MODULE 6 : TOUR DE SIGNALISATION (remplace Buzzer)
#
#  Logique :
#    Aucun défaut          → Verte allumée (fixe), Jaune OFF, Rouge OFF
#    Défaut 1-2 pts        → Jaune allumée + Buzzer bip court
#    Défaut 3-4 pts / TROU → Rouge allumée + Buzzer bip urgent
#
#  Relais : actif LOW (GPIO.LOW = relais fermé = lampe allumée)
#  Si ton module relais est actif HIGH, inverse LOW↔HIGH ci-dessous.
# ════════════════════════════════════════════════════════════════════

def init_tour():
    """Initialise les 4 sorties GPIO de la tour de signalisation."""
    global tour_initialisee
    try:
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        for pin in [PIN_VERT, PIN_JAUNE, PIN_ROUGE, PIN_BUZZER]:
            GPIO.setup(pin, GPIO.OUT)
            GPIO.output(pin, GPIO.HIGH)   # relais ouvert = lampe éteinte au démarrage

        # État initial : vert allumé → système prêt
        GPIO.output(PIN_VERT, GPIO.LOW)

        tour_initialisee = True
        print(f"[TOUR] Initialisée — GPIO Vert={PIN_VERT} "
              f"Jaune={PIN_JAUNE} Rouge={PIN_ROUGE} Buzzer={PIN_BUZZER}")
    except Exception as e:
        tour_initialisee = False
        print(f"[TOUR] Init échouée (mode test sans GPIO): {e}")


def _set_lampes(vert, jaune, rouge):
    """
    Commande directe des 3 lampes.
    True = allumée (GPIO.LOW), False = éteinte (GPIO.HIGH).
    Relais actif LOW — inverser si actif HIGH.
    """
    if not tour_initialisee:
        return
    try:
        GPIO.output(PIN_VERT,  GPIO.LOW  if vert  else GPIO.HIGH)
        GPIO.output(PIN_JAUNE, GPIO.LOW  if jaune else GPIO.HIGH)
        GPIO.output(PIN_ROUGE, GPIO.LOW  if rouge else GPIO.HIGH)
    except Exception as e:
        print(f"[TOUR] Erreur GPIO lampes: {e}")


def _bip_buzzer(nb_bips, duree_on=0.15, duree_off=0.1):
    """
    Émet nb_bips bips sur le buzzer de la tour.
    Bloquant — à appeler depuis un thread dédié.
    """
    if not tour_initialisee:
        return
    try:
        for _ in range(nb_bips):
            GPIO.output(PIN_BUZZER, GPIO.LOW)    # buzzer ON
            time.sleep(duree_on)
            GPIO.output(PIN_BUZZER, GPIO.HIGH)   # buzzer OFF
            time.sleep(duree_off)
    except Exception as e:
        print(f"[TOUR] Erreur GPIO buzzer: {e}")


def tour_defaut(demerit):
    """
    Déclenche la tour selon le niveau de démérit.
    Appelé à chaque détection de défaut.

      demerit 1-2 → Jaune + 1 bip court
      demerit 3-4 → Rouge clignotante + 3 bips urgents
    """
    global tour_thread_actif, tour_etat_actuel

    with tour_lock:
        if demerit <= 2:
            nouvel_etat = 'jaune'
        else:
            nouvel_etat = 'rouge'

        # Si même état déjà actif → on ne relance pas le thread
        if tour_etat_actuel == nouvel_etat and tour_thread_actif:
            return

        tour_thread_actif = True
        tour_etat_actuel  = nouvel_etat

    def _run(etat):
        global tour_thread_actif
        try:
            if etat == 'jaune':
                # Jaune fixe + 1 bip court
                _set_lampes(vert=False, jaune=True, rouge=False)
                _bip_buzzer(nb_bips=1, duree_on=0.15, duree_off=0.1)

            elif etat == 'rouge':
                # Rouge clignotante + 3 bips urgents
                _bip_buzzer(nb_bips=3, duree_on=0.2, duree_off=0.1)
                # Clignote tant que l'état rouge est actif
                while True:
                    with tour_lock:
                        if not tour_thread_actif or tour_etat_actuel != 'rouge':
                            break
                    _set_lampes(vert=False, jaune=False, rouge=True)
                    time.sleep(0.4)
                    with tour_lock:
                        if not tour_thread_actif or tour_etat_actuel != 'rouge':
                            break
                    _set_lampes(vert=False, jaune=False, rouge=False)
                    time.sleep(0.3)

        except Exception as e:
            print(f"[TOUR] Thread erreur: {e}")
        finally:
            pass

    threading.Thread(target=_run, args=(nouvel_etat,), daemon=True).start()


def tour_ok():
    """Pas de défaut → Verte fixe, tout le reste éteint + buzzer OFF."""
    global tour_thread_actif, tour_etat_actuel
    with tour_lock:
        if tour_etat_actuel == 'vert' and not tour_thread_actif:
            return
        tour_thread_actif = False
        tour_etat_actuel  = 'vert'
    if not tour_initialisee:
        return
    try:
        GPIO.output(PIN_BUZZER, GPIO.HIGH)   # buzzer OFF
        _set_lampes(vert=True, jaune=False, rouge=False)
    except Exception as e:
        print(f"[TOUR] Erreur tour_ok: {e}")


def tour_stop_total():
    """Éteint tout — appelé à l'arrêt du programme."""
    global tour_thread_actif, tour_etat_actuel
    with tour_lock:
        tour_thread_actif = False
        tour_etat_actuel  = None
    if not tour_initialisee:
        return
    try:
        GPIO.output(PIN_BUZZER, GPIO.HIGH)
        _set_lampes(vert=False, jaune=False, rouge=False)
        print("[TOUR] Arrêt total")
    except Exception as e:
        print(f"[TOUR] Erreur stop: {e}")


def test_tour():
    """Séquence de test au démarrage : allume chaque lampe 0.5s."""
    if not tour_initialisee:
        print("[TOUR] Non initialisée — test ignoré")
        return
    print("[TOUR] Test séquentiel...")
    _set_lampes(vert=True,  jaune=False, rouge=False); time.sleep(0.5)
    _set_lampes(vert=False, jaune=True,  rouge=False); time.sleep(0.5)
    _set_lampes(vert=False, jaune=False, rouge=True);  time.sleep(0.5)
    _bip_buzzer(nb_bips=2, duree_on=0.1, duree_off=0.1)
    _set_lampes(vert=True,  jaune=False, rouge=False)   # retour état OK
    print("[TOUR] Test OK")


# ════════════════════════════════════════════════════════════════════
#  MODULE 7 : AUTHENTIFICATION / SESSION  (identique v4.0)
# ════════════════════════════════════════════════════════════════════

def metadata_callback(request):
    global last_metadata
    last_metadata = request.get_metadata()

def charger_labels(path):
    if not os.path.exists(path):
        print(f"[WARN] Labels non trouvé → défauts: {CLASSES_DEFAULT}")
        return list(CLASSES_DEFAULT)
    with open(path) as f:
        lbls = [l.strip() for l in f if l.strip()]
    print(f"[INFO] Labels ({len(lbls)}): {lbls}")
    return lbls

def login():
    try:
        r = requests.post(BACKEND_URL + "/api/auth/login",
                          json={"email": EMAIL, "password": PASSWORD}, timeout=5)
        if r.status_code != 200: return None
        raw = r.text.strip()
        if raw.startswith('"') and raw.endswith('"'): return raw[1:-1]
        try:
            data = r.json()
            if isinstance(data, dict):
                t = (data.get("token") or data.get("accessToken")
                     or data.get("jwt") or data.get("access_token"))
                if t: return t
        except Exception: pass
        if raw and not raw.startswith('{') and not raw.startswith('['): return raw
        return None
    except Exception as e:
        print(f"[ERROR] Login: {e}"); return None

def get_valid_token():
    global token
    if not token: token = login()
    return token

def get_session_depuis_backend(tok):
    try:
        r = requests.get(BACKEND_URL + "/api/pi/session-active",
                         headers={"Authorization": "Bearer " + tok}, timeout=5)
        if r.status_code in (401, 403): return None, True
        if r.status_code != 200: return None, False
        sid = r.text.strip().strip('"')
        return (None, False) if not sid or sid == "null" else (sid, False)
    except Exception as e:
        print(f"[WARN] get_session: {e}"); return None, False

def attendre_session_ouverte(tok, timeout=300):
    print("\n[SESSION] En attente — ouvre une session dans l'app...")
    t0 = time.time()
    while time.time() - t0 < timeout:
        sid, expired = get_session_depuis_backend(tok)
        if expired:
            tok = login()
            if not tok: return None
        if sid:
            print(f"[SESSION] Session reçue : {sid}"); return sid
        elapsed = int(time.time() - t0)
        if elapsed > 0 and elapsed % 15 == 0:
            print(f"[SESSION] {elapsed}s — en attente...")
        time.sleep(3)
    print("[SESSION] Timeout."); return None

def surveiller_session():
    global current_session_id, token
    while True:
        time.sleep(5)
        tok = get_valid_token()
        if not tok: continue
        sid, expired = get_session_depuis_backend(tok)
        if expired: token = login(); continue
        with session_lock:
            if sid != current_session_id:
                print(f"[SESSION] {'Nouvelle: '+str(sid) if sid else 'Arrêtée'}")
                current_session_id = sid

def get_current_session():
    with session_lock: return current_session_id


# ════════════════════════════════════════════════════════════════════
#  MODULE 8 : LOGIQUE D'ENVOI (identique v4.0)
# ════════════════════════════════════════════════════════════════════

def doit_envoyer(label_actuel):
    global dernier_label_envoye, dernier_temps_envoye
    now = time.time()
    if label_actuel != dernier_label_envoye:
        return now - dernier_temps_envoye >= INTERVAL_AUTRE_DEFAUT
    return now - dernier_temps_envoye >= INTERVAL_MEME_DEFAUT

def marquer_envoye(label):
    global dernier_label_envoye, dernier_temps_envoye
    dernier_label_envoye = label
    dernier_temps_envoye = time.time()


# ════════════════════════════════════════════════════════════════════
#  MODULES 9–11 : EXTRACTION / AFFICHAGE (identiques v4.0)
# ════════════════════════════════════════════════════════════════════

def extraire_detections(metadata, frame_w, frame_h, frame_bgr):
    if metadata is None: return []
    outputs = None
    try: outputs = imx500.get_outputs(metadata, add_batch=True)
    except Exception: pass
    if outputs is None:
        try: outputs = imx500.get_outputs(metadata)
        except Exception: pass
    if outputs is None or len(outputs) < 4: return []
    return _parse_outputs(outputs, frame_w, frame_h, frame_bgr)

def _parse_outputs(outputs, frame_w, frame_h, frame_bgr):
    detections = []
    try:
        boxes_raw   = np.array(outputs[0]).squeeze()
        scores_raw  = np.atleast_1d(np.array(outputs[1]).squeeze())
        classes_raw = np.atleast_1d(np.array(outputs[2]).squeeze())
        nb_valid    = int(np.array(outputs[3]).flatten()[0])
        if nb_valid == 0: return []
        scale_x = frame_w / MODEL_W; scale_y = frame_h / MODEL_H
        n = min(nb_valid, len(scores_raw))
        for idx in range(n):
            conf = float(scores_raw[idx])
            if conf < THRESHOLD: continue
            cls = int(round(float(classes_raw[idx])))
            if cls < 0 or cls >= len(labels): continue
            lbl = labels[cls]
            if boxes_raw.ndim < 2 or idx >= len(boxes_raw): continue
            box = boxes_raw[idx]
            if len(box) < 4: continue
            x1p = max(0, min(int(box[0]*scale_x), frame_w-1))
            y1p = max(0, min(int(box[1]*scale_y), frame_h-1))
            x2p = max(0, min(int(box[2]*scale_x), frame_w-1))
            y2p = max(0, min(int(box[3]*scale_y), frame_h-1))
            if x2p <= x1p or y2p <= y1p: continue
            if x2p - x1p < 10 or y2p - y1p < 10: continue
            mesures = mesurer_defaut_precis(frame_bgr, (x1p, y1p, x2p, y2p), lbl)
            demerit, cat_msg, statut = calculer_demerit(lbl, mesures['longueur_cm'])
            msg_q = message_qualite(demerit)
            detections.append({
                'label': lbl, 'score': conf, 'bbox': (x1p, y1p, x2p, y2p),
                'longueur_cm': mesures['longueur_cm'], 'largeur_cm': mesures['largeur_cm'],
                'longueur_inch': mesures['longueur_inch'], 'largeur_inch': mesures['largeur_inch'],
                'methode': mesures.get('methode','?'), 'type_tissu': mesures.get('type_tissu','?'),
                'demerit': demerit, 'categorie_msg': cat_msg,
                'statut': statut, 'msg_qualite': msg_q,
            })
    except Exception as e:
        print(f"[ERROR] _parse_outputs: {e}")
        import traceback; traceback.print_exc()
    return detections

def dessiner_detections(frame, detections, session_id):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        lbl=det['label']; score=det['score']; demerit=det['demerit']
        statut=det.get('statut',''); color=COULEURS.get(lbl, COULEUR_DEFAULT)
        x1,y1,x2,y2 = det['bbox']
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,3)
        cv2.rectangle(frame,(x1+2,y1+2),(x2-2,y2-2),(255,255,255),1)
        coin=18; ep=4
        for px,py,dx,dy in [(x1,y1,+1,+1),(x2,y1,-1,+1),(x1,y2,+1,-1),(x2,y2,-1,-1)]:
            cv2.line(frame,(px,py),(px+dx*coin,py),color,ep)
            cv2.line(frame,(px,py),(px,py+dy*coin),color,ep)
        tissu_s=det.get('type_tissu','?')[:3].upper(); methode_s=det.get('methode','?')[:10]
        txt=(f"{lbl.upper()} {score*100:.0f}% | {det['longueur_cm']}cm "
             f"({det['longueur_inch']}\") | {demerit}pt [{statut}] [{methode_s}] [{tissu_s}]")
        (tw,th),_=cv2.getTextSize(txt,font,0.42,2)
        pad=5; by1=max(0,y1-th-2*pad); by2=y1 if by1>0 else y2+th+2*pad
        if by1==0: by1=y2
        cv2.rectangle(frame,(x1,by1),(x1+tw+2*pad,by2),color,-1)
        cv2.putText(frame,txt,(x1+pad,by2-pad),font,0.42,(255,255,255),2,cv2.LINE_AA)
    best=detections[0]; col_b=COULEURS.get(best['label'],COULEUR_DEFAULT)
    noms="  |  ".join(f"{d['label'].upper()} {d['score']*100:.0f}% {d['demerit']}pt" for d in detections)
    cv2.rectangle(frame,(0,h-44),(w,h),col_b,-1)
    cv2.putText(frame,f"4-Point System : {noms}",(10,h-12),font,0.48,(255,255,255),2,cv2.LINE_AA)
    if session_id:
        cv2.putText(frame,f"Session: {session_id[:8]}...",(w-210,25),font,0.45,(100,255,100),1,cv2.LINE_AA)
    return frame

def dessiner_bbox_sur_capture(frame, detections):
    ann=frame.copy(); h,w=ann.shape[:2]; font=cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        lbl=det['label']; score=det['score']; demerit=det['demerit']
        statut=det.get('statut',''); color=COULEURS.get(lbl,COULEUR_DEFAULT)
        x1,y1,x2,y2=det['bbox']
        ov=ann.copy(); cv2.rectangle(ov,(x1,y1),(x2,y2),color,-1)
        cv2.addWeighted(ov,0.15,ann,0.85,0,ann)
        cv2.rectangle(ann,(x1,y1),(x2,y2),color,3)
        coin=20; ep=4
        for px,py,dx,dy in [(x1,y1,+1,+1),(x2,y1,-1,+1),(x1,y2,+1,-1),(x2,y2,-1,-1)]:
            cv2.line(ann,(px,py),(px+dx*coin,py),color,ep)
            cv2.line(ann,(px,py),(px,py+dy*coin),color,ep)
        cx=(x1+x2)//2; cy=(y1+y2)//2
        cv2.drawMarker(ann,(cx,cy),color,cv2.MARKER_CROSS,18,2,cv2.LINE_AA)
        txt=(f"{lbl.upper()} {score*100:.0f}% | {det['longueur_cm']}cm "
             f"({det['longueur_inch']}\") | {demerit}pts [{statut}] | "
             f"tissu={det.get('type_tissu','?')} | {det.get('methode','?')}")
        (tw,th),_=cv2.getTextSize(txt,font,0.44,2)
        pad=6; by1=y1-th-2*pad-2; by2=y1-2
        if by1<0: by1=y2+2; by2=y2+th+2*pad+2
        cv2.rectangle(ann,(x1,by1),(x1+tw+2*pad,by2),color,-1)
        cv2.rectangle(ann,(x1,by1),(x1+tw+2*pad,by2),(255,255,255),1)
        cv2.putText(ann,txt,(x1+pad,by2-pad),font,0.44,(255,255,255),2,cv2.LINE_AA)
    best=detections[0]; col_b=COULEURS.get(best['label'],COULEUR_DEFAULT)
    noms="  |  ".join(f"{d['label'].upper()} {d['score']*100:.0f}% | "
                      f"{d['longueur_cm']}cm | {d['demerit']}pt [{d.get('statut','')}]"
                      for d in detections)
    cv2.rectangle(ann,(0,h-48),(w,h),(20,20,20),-1)
    cv2.rectangle(ann,(0,h-48),(w,h-46),col_b,-1)
    cv2.putText(ann,f"4-Point: {noms}",(10,h-16),font,0.43,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(ann,time.strftime("%d/%m/%Y  %H:%M:%S"),(10,28),font,0.55,(200,200,200),1,cv2.LINE_AA)
    return ann


# ════════════════════════════════════════════════════════════════════
#  MODULE 12 : ENVOI BACKEND (identique v4.0)
# ════════════════════════════════════════════════════════════════════

def send_defect_thread(tok, session_id, det, frame_bgr):
    global token
    type_map = {'dechirure':'DECHIRURE','file_tire':'FIL_TIRE','tache':'TACHE','trou':'TROU'}
    defect_type = type_map.get(det['label'].lower(), det['label'].upper())
    for attempt in range(2):
        try:
            tok_clean = tok.strip().strip('"')
            if not tok_clean: return
            tmp = "/tmp/defect.jpg"
            cv2.imwrite(tmp, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(tmp, "rb") as f: img_bytes = f.read()
            r = requests.post(
                BACKEND_URL + "/api/defects/from-camera",
                params={"sessionId": session_id, "type": defect_type,
                        "longueur": det['longueur_cm'], "largeur": det['largeur_cm'],
                        "unite": "CM"},
                files={"image": ("defect.jpg", img_bytes, "image/jpeg")},
                headers={"Authorization": "Bearer " + tok_clean},
                timeout=15
            )
            if r.status_code == 200:
                data = r.json()
                dp_backend = data.get('demeritPoint','?')
                if str(dp_backend) != str(det['demerit']):
                    print(f"[WARN] Incohérence démérit Pi={det['demerit']} Backend={dp_backend}")
                else:
                    print(f"[BACKEND] OK | {defect_type} | "
                          f"L={det['longueur_cm']}cm | demerit={det['demerit']}pts")
                return
            elif r.status_code in (401,403):
                token = login()
                if not token: return
                tok = token; continue
            else:
                print(f"[WARN] HTTP {r.status_code}"); return
        except Exception as e:
            print(f"[WARN] send_defect attempt {attempt+1}: {e}"); return

def send_defect_async(tok, session_id, det, frame_bgr):
    threading.Thread(target=send_defect_thread,
                     args=(tok, session_id, det, frame_bgr.copy()), daemon=True).start()


# ════════════════════════════════════════════════════════════════════
#  MODULE 13 : MAIN
# ════════════════════════════════════════════════════════════════════

def main():
    global imx500, picam2, labels, last_metadata, token
    global current_session_id, MODEL_W, MODEL_H, CM_PAR_PIXEL

    print("\n" + "="*70)
    print("  TEXTILE DEFECT DETECTION — detection_notification.py v5.0")
    print("  Tour de signalisation 3 couleurs | Système 4-Point")
    print("="*70 + "\n")

    # ── Tour de signalisation
    print("[STEP 0] Tour de signalisation...")
    init_tour()
    test_tour()
    print("[STEP 0] OK\n")

    # ── Login
    print("[STEP 1] Login...")
    token = login()
    if not token:
        print("[FATAL] Login échoué"); tour_stop_total()
        if tour_initialisee: GPIO.cleanup()
        return
    print("[STEP 1] OK\n")

    # ── Labels
    print("[STEP 2] Labels...")
    labels = charger_labels(LABELS_PATH)
    print(f"[STEP 2] OK → {labels}\n")

    # ── Modèle IMX500
    print("[STEP 3] Modèle IMX500...")
    try:
        imx500 = IMX500(MODEL_PATH)
        MODEL_W, MODEL_H = imx500.get_input_size()
        CM_PAR_PIXEL = ZONE_REELLE_CM / MODEL_W
        print(f"[STEP 3] OK | {MODEL_W}×{MODEL_H} | CM/px={CM_PAR_PIXEL:.6f}\n")
    except Exception as e:
        print(f"[FATAL] Modèle: {e}"); tour_stop_total()
        if tour_initialisee: GPIO.cleanup()
        return

    # ── Caméra
    print("[STEP 4] Caméra...")
    try:
        picam2 = Picamera2(imx500.camera_num)
        config = picam2.create_preview_configuration(
            main={"size": (MODEL_W, MODEL_H), "format": "YUV420"}, buffer_count=4)
        picam2.configure(config)
        picam2.pre_callback = metadata_callback
        picam2.start()
        print(f"[STEP 4] Caméra OK | {MODEL_W}×{MODEL_H}\n")
    except Exception as e:
        print(f"[FATAL] Caméra: {e}"); tour_stop_total()
        if tour_initialisee: GPIO.cleanup()
        return

    # ── Session
    print("[STEP 5] En attente d'une session...")
    sid = attendre_session_ouverte(token, timeout=300)
    if not sid:
        print("[FATAL] Aucune session reçue."); picam2.stop()
        tour_stop_total()
        if tour_initialisee: GPIO.cleanup()
        return
    with session_lock: current_session_id = sid
    print(f"[STEP 5] OK → Session : {current_session_id}\n")

    threading.Thread(target=surveiller_session, daemon=True).start()

    print("[INFO] Stabilisation 5s..."); time.sleep(5)
    print("[INFO] GO ! | Q = quitter")

    cv2.namedWindow("Detection Textile", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Detection Textile", MODEL_W, MODEL_H)

    frame_count=0; defect_count=0; defauts_session=[]; t0=time.time()

    while True:
        frame_count += 1
        try:
            frame_yuv = picam2.capture_array("main")
            if frame_yuv is None: continue
            frame        = cv2.cvtColor(frame_yuv, cv2.COLOR_YUV2BGR_I420)
            frame_propre = frame.copy()
        except Exception as e:
            print(f"[ERROR] Capture: {e}"); continue

        sid_now          = get_current_session()
        frame_h, frame_w = frame.shape[:2]
        detections = extraire_detections(last_metadata, frame_w, frame_h, frame_propre)

        if detections:
            detections.sort(key=lambda d: d['score'], reverse=True)
            label_actuel = detections[0]['label']
            demerit_max  = max(d['demerit'] for d in detections)

            # ── TOUR DE SIGNALISATION ──────────────────────────────
            tour_defaut(demerit_max)
            # ──────────────────────────────────────────────────────

            frame = dessiner_detections(frame, detections, sid_now)

            if sid_now and doit_envoyer(label_actuel):
                tok = get_valid_token()
                if tok:
                    defect_count += 1
                    det_p = detections[0]
                    defauts_session.append(det_p)
                    frame_ann = dessiner_bbox_sur_capture(frame_propre, detections)
                    send_defect_async(tok, sid_now, det_p, frame_ann)
                    marquer_envoye(label_actuel)
                    print(f"[ENVOYÉ] #{defect_count} | {label_actuel.upper()} | "
                          f"demerit={det_p['demerit']}pts [{det_p.get('statut','')}]")
            elif not sid_now:
                print("[WARN] Pas de session active")

        else:
            # ── PAS DE DÉFAUT → Verte ──────────────────────────────
            tour_ok()
            # ──────────────────────────────────────────────────────
            h_f, w_f = frame.shape[:2]
            cv2.rectangle(frame,(0,h_f-44),(w_f,h_f),(40,140,40),-1)
            sid_l = (sid_now[:8]+"...") if sid_now else "PAS DE SESSION"
            cv2.putText(frame,f"OK — Aucun defaut | Session: {sid_l}",
                        (10,h_f-12),cv2.FONT_HERSHEY_SIMPLEX,0.50,(255,255,255),2,cv2.LINE_AA)

        fps = frame_count / max(time.time()-t0, 1e-6)
        cv2.rectangle(frame,(0,0),(frame.shape[1],40),(20,20,20),-1)
        cv2.putText(frame,
                    f"FPS:{fps:.1f} | Frame:{frame_count} | Envoyes:{defect_count} | Q=quit",
                    (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.44,(255,255,255),1)
        cv2.imshow("Detection Textile", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Arrêt demandé"); break

    # ── Nettoyage
    tour_stop_total()
    try: picam2.stop()
    except Exception: pass
    try: cv2.destroyAllWindows()
    except Exception: pass
    if tour_initialisee:
        try: GPIO.cleanup()
        except Exception: pass

    total = time.time()-t0
    print(f"\n{'='*55}")
    print(f"  STATISTIQUES FINALES")
    print(f"{'='*55}")
    print(f"Durée : {total:.1f}s | Frames : {frame_count} | "
          f"FPS moy : {frame_count/max(total,1):.1f}")
    print(f"Défauts envoyés : {defect_count}")
    if defauts_session:
        total_pts = sum(d.get('demerit',0) for d in defauts_session)
        print(f"Total pts demerit : {total_pts} pts")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()