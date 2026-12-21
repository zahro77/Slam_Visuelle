# Slam Visuelle — stéréovision, odométrie visuelle et SLAM visuel-inertiel pour un véhicule

Système de perception et de localisation pour une voiture, écrit en **Python / ROS 2 Humble** :
deux caméras RGB monoculaires forment une **paire stéréo** ; l'**odométrie visuelle** est fusionnée avec
une **centrale inertielle (IMU)** dans un **filtre de Kalman à état d'erreur (ESKF)** qui intègre un
**modèle dynamique du véhicule** ; un **SLAM inspiré d'ORB-SLAM3** construit enfin une carte 3D et corrige
la dérive par fermeture de boucle.

Le système a été développé et évalué sur un SUV simulé dans une ville (NVIDIA Isaac Sim 5.1), ce qui donne
une **vérité terrain exacte** pour mesurer la précision. La scène de simulation n'est pas incluse dans ce
dépôt : seuls les packages ROS 2 le sont, et ils fonctionnent avec n'importe quelle source publiant les
mêmes topics (vraies caméras, bag ROS 2…).

![Le SUV dans la ville simulée](docs/environnement_suv.jpg)

---

## Sommaire

1. [Objectifs](#1-objectifs)
2. [Architecture](#2-architecture)
3. [Le banc stéréo et sa calibration](#3-le-banc-stéréo-et-sa-calibration)
4. [Stéréovision : de deux images à la profondeur](#4-stéréovision--de-deux-images-à-la-profondeur)
5. [Odométrie visuelle stéréo](#5-odométrie-visuelle-stéréo)
6. [Fusion IMU + stéréo : ESKF et modèle du véhicule](#6-fusion-imu--stéréo--eskf-et-modèle-du-véhicule)
7. [SLAM inspiré d'ORB-SLAM3](#7-slam-inspiré-dorb-slam3)
8. [Résultats](#8-résultats)
9. [Installation et utilisation](#9-installation-et-utilisation)
10. [Limites et améliorations](#10-limites-et-améliorations)

---

## 1. Objectifs

Le projet poursuit trois objectifs, chacun bâti sur le précédent :

| # | Objectif | Package | Sortie |
|---|----------|---------|--------|
| 1 | **Construire une paire stéréo** à partir de deux caméras monoculaires RGB (SG5-IMX490C) : calibration, rectification, disparité, profondeur, nuage de points | `stereovision` | `/stereo/disparity`, `/stereo/depth`, `/stereo/points` |
| 2 | **Odométrie visuelle stéréo** : estimer le mouvement du véhicule à partir des seules images, puis la **fusionner avec l'IMU** grâce à un ESKF et à un modèle de véhicule | `stereovision` | `/stereo/odom`, `/imu_stereo/odom` |
| 3 | **SLAM visuel-inertiel** façon ORB-SLAM3 : carte 3D, carte d'occupation 2D, ajustement de faisceaux, fermeture de boucle | `slam` | `/slam/odom`, `/slam/map`, `/slam/grid` |

Contrainte importante : **le système n'utilise jamais la vérité terrain**. Elle ne sert qu'à l'évaluation
(`trajectory_evaluator_node`), comme sur un vrai véhicule où elle n'existe pas.

## 2. Architecture

```mermaid
flowchart LR
    CL[Caméra gauche<br/>1024x576 RGB] --> S[stereo_node<br/>SGBM]
    CR[Caméra droite] --> S
    S -- profondeur --> VO[visual_odometry_node<br/>GFTT + KLT + PnP]
    CL --> VO
    IMU[IMU 240 Hz] --> F[imu_odom_node<br/>ESKF + modèle véhicule]
    VO -- mouvement relatif --> F
    F -- /imu_stereo/odom --> SL[slam_node<br/>ORB, BA local, boucles]
    S -- images + profondeur --> SL
    SL --> M[carte 3D, grille 2D,<br/>trajectoire optimisée]
```

| Package | Rôle |
|---------|------|
| `stereovision` | calibration, stéréo (`stereo_node`), odométrie visuelle (`visual_odometry_node`), fusion IMU (`imu_odom_node`), évaluation (`trajectory_evaluator_node`) |
| `slam` | SLAM stéréo-inertiel (`slam_node`), vocabulaire ORB pour la reconnaissance de lieux |
| `joystick_node` | interface Qt de conduite (clavier → commande Ackermann), modèle de transmission, limiteur de vitesse |

Les algorithmes sont dans des modules **sans ROS** (`stereo_matcher.py`, `visual_odometry.py`, `eskf.py`,
`slam_system.py`, `optim.py`…), testés unitairement ; les nodes ne font que l'interface ROS.

## 3. Le banc stéréo et sa calibration

Deux caméras **SG5-IMX490C-5300-GMSL2 (optique H110SA)** sont montées sur le toit du véhicule, côte à côte,
avec une **base de 20 cm**. Elles sont modélisées comme des sténopés sans distorsion, 1024 × 576 px,
**champ horizontal 90°** (vertical 58,7°).

![Paire stéréo gauche / droite](docs/stereo_paire.jpg)

### Paramètres intrinsèques

Matrice de calibration $K$ (identique pour les deux caméras), distorsion nulle :

$$
K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
  = \begin{bmatrix} 512 & 0 & 512 \\ 0 & 512 & 288 \\ 0 & 0 & 1 \end{bmatrix} \text{ px},
\qquad D = (k_1, k_2, p_1, p_2, k_3) = (0, 0, 0, 0, 0)
$$

$f_x = f / \text{ouverture}_h \cdot W = 4{,}32 / 8{,}64 \cdot 1024 = 512$ px (focale 4,32 mm, capteur 8,64 × 4,86 mm).

### Paramètres extrinsèques

Repères optiques : $x$ à droite, $y$ vers le bas, $z$ vers l'avant. Rotation et translation de la caméra
gauche vers la droite ($x_d = R\,x_g + T$) :

$$
R = I_3, \qquad T = \begin{bmatrix} -0{,}20 & 0 & 0 \end{bmatrix}^\top \text{ m}
\qquad\Rightarrow\qquad B = \lVert T \rVert = 0{,}20 \text{ m}, \quad f B = 102{,}4 \text{ px·m}
$$

Matrices de projection après rectification ($P_2$ contient la base) et matrice de reprojection $Q$
($[X\ Y\ Z\ W]^\top = Q\,[u\ v\ d\ 1]^\top$) :

$$
P_1 = \begin{bmatrix} 512 & 0 & 512 & 0 \\ 0 & 512 & 288 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}, \quad
P_2 = \begin{bmatrix} 512 & 0 & 512 & -102{,}4 \\ 0 & 512 & 288 & 0 \\ 0 & 0 & 1 & 0 \end{bmatrix}, \quad
Q = \begin{bmatrix} 1 & 0 & 0 & -512 \\ 0 & 1 & 0 & -288 \\ 0 & 0 & 0 & 512 \\ 0 & 0 & 5 & 0 \end{bmatrix}
$$

Pose des capteurs dans le repère du véhicule `base_link` ($x$ avant, $y$ gauche, $z$ haut), $T_{AB}$ = pose
de $B$ dans $A$ :

$$
T_{\text{base,cam\_g}} = \begin{bmatrix} 0 & 0 & 1 & 1{,}50 \\ -1 & 0 & 0 & 0{,}10 \\ 0 & -1 & 0 & 1{,}06 \\ 0 & 0 & 0 & 1 \end{bmatrix},\quad
T_{\text{base,cam\_d}} = \begin{bmatrix} 0 & 0 & 1 & 1{,}50 \\ -1 & 0 & 0 & -0{,}10 \\ 0 & -1 & 0 & 1{,}06 \\ 0 & 0 & 0 & 1 \end{bmatrix},\quad
T_{\text{base,imu}} = \begin{bmatrix} 1 & 0 & 0 & 0{,}033 \\ 0 & 1 & 0 & 0{,}005 \\ 0 & 0 & 1 & 0{,}532 \\ 0 & 0 & 0 & 1 \end{bmatrix}
$$

Toutes ces matrices sont dans [`stereovision/config/stereo_calibration.yaml`](src/stereovision/config/stereo_calibration.yaml).
`calibration_node` les compare au `camera_info` et aux TF publiés (rapport d'écarts en px / mm) et peut
régénérer le fichier depuis ROS seul (`write_from_ros:=true`).

## 4. Stéréovision : de deux images à la profondeur

### 4.1 Principe géométrique

Après **rectification**, les deux images sont dans le même plan et les lignes épipolaires sont horizontales :
un point 3D $(X, Y, Z)$ se projette sur la **même ligne** $v$ dans les deux images, décalé d'une
**disparité** $d = u_g - u_d$. Par similitude de triangles :

$$
d = \frac{f\,B}{Z} \quad\Longrightarrow\quad Z = \frac{f\,B}{d}, \qquad X = \frac{(u - c_x)\,Z}{f_x}, \qquad Y = \frac{(v - c_y)\,Z}{f_y}
$$

La profondeur est inversement proportionnelle à la disparité. En dérivant, une erreur de disparité
$\delta d$ donne une erreur de profondeur qui croît **avec le carré de la distance** :

$$
\delta Z = \frac{Z^2}{f B}\,\delta d
$$

C'est la loi fondamentale du banc : avec $fB = 102{,}4$ px·m et un appariement précis à 0,25 px,
$\delta Z \approx$ 6 cm à 5 m, 25 cm à 10 m, **1 m à 20 m**, 4 m à 40 m.

| Grandeur | Valeur | Origine |
|----------|--------|---------|
| Profondeur minimale | **0,80 m** | $fB / d_{max}$ avec 128 disparités |
| Disparité de 1 px | 102 m | limite théorique absolue |
| Portée à < 5 % d'erreur (0,25 px) | ≈ 20 m | $\delta Z / Z = Z\,\delta d / fB$ |
| Portée à < 10 % d'erreur | ≈ 40 m | idem |
| Bande gauche sans profondeur | 128 px | zone vue par une seule caméra |

### 4.2 Appariement : Semi-Global Block Matching (SGBM)

Pour chaque pixel gauche, il faut trouver le pixel homologue sur la même ligne de l'image droite. Un
appariement purement local (comparer des fenêtres) échoue sur les zones peu texturées (route, murs lisses).
**SGM** (Hirschmüller, 2008) ajoute une régularisation : il minimise l'énergie

$$
E(D) = \sum_{p} C(p, D_p) \;+\; \sum_{q \in \mathcal{N}_p} P_1\,\mathbb{1}\big[|D_p - D_q| = 1\big] \;+\; \sum_{q \in \mathcal{N}_p} P_2\,\mathbb{1}\big[|D_p - D_q| > 1\big]
$$

- $C(p, d)$ : coût d'appariement du pixel $p$ à la disparité $d$ (dissimilarité de Birchfield–Tomasi sur
  des blocs de 5 × 5, après un filtre de gradient horizontal) ;
- $P_1$ pénalise les petits changements de disparité (surfaces inclinées comme la route), $P_2 > P_1$ les
  sauts (bords d'objets). Ici $P_1 = 8 \cdot 5^2$, $P_2 = 32 \cdot 5^2$.

La minimisation 2D exacte est NP-difficile ; SGM l'approche en **agrégeant les coûts le long de plusieurs
directions 1D** (programmation dynamique, mode `3WAY` d'OpenCV) :

$$
L_r(p, d) = C(p, d) + \min\Big(L_r(p-r, d),\ L_r(p-r, d\pm1) + P_1,\ \min_k L_r(p-r, k) + P_2\Big) - \min_k L_r(p-r, k)
$$

puis $S(p, d) = \sum_r L_r(p, d)$ et la disparité retenue est $\arg\min_d S(p, d)$, affinée au **sous-pixel**
par une parabole sur les trois coûts voisins.

**Filtrage des erreurs** :
- test d'unicité (le meilleur coût doit battre le second de 10 %) ;
- **cohérence gauche-droite** : la disparité calculée de droite à gauche doit retomber sur le même pixel (± 1 px) — élimine les occultations ;
- suppression des petites taches isolées (*speckle*, fenêtres < 100 px) ;
- plage utile 0,8–80 m ; les pixels rejetés (ciel, zones sans texture) valent `NaN`.

Le filtre WLS (lissage guidé par l'image) est disponible mais **désactivé** : il « aplatit » les surfaces
inclinées et biaisait la profondeur de la route de 15 %.

| Image gauche | Disparité (chaud = proche) | Profondeur (rouge = proche) |
|---|---|---|
| ![](docs/live_gauche_petite.jpg) | ![](docs/disparite.png) | ![](docs/profondeur.png) |

### 4.3 Vérification des points par corrélation (NCC)

Les façades à fenêtres répétées trompent SGBM d'une période entière (une tour à 125 m mesurée à 17 m).
Pour les points utilisés en odométrie et en SLAM, chaque disparité est donc **revérifiée** par corrélation
croisée normalisée le long de l'épipolaire :

$$
\text{NCC}(d) = \frac{\sum_{i} \big(I_g(i) - \bar I_g\big)\big(I_d(i - d) - \bar I_d\big)}
{\sqrt{\sum_i \big(I_g(i) - \bar I_g\big)^2 \sum_i \big(I_d(i-d) - \bar I_d\big)^2}}
$$

Un point est gardé si le pic de NCC dépasse 0,8, s'il n'existe **pas de second pic proche** (texture
périodique, marge 0,1) et s'il coïncide à 1 px près avec la disparité SGBM.

### 4.4 Résultats mesurés

Pour mesurer la précision **sans vérité de profondeur**, on utilise la route : c'est un plan connu, et pour
un pixel de route la profondeur attendue est $Z = f_y\,h / (v - c_y)$ ($h$ = hauteur de la caméra).

![Précision de la profondeur](docs/precision_profondeur.png)

| Distance | Biais | Erreur (68 % des pixels) |
|----------|-------|--------------------------|
| 2–4 m | −0,1 % | **0,7 %** |
| 8–10 m | +0,5 % | 2,6 % |
| 15–20 m | +0,3 % | 5,6 % |
| 25–30 m | +1,1 % | 6,2 % |
| 30–40 m | +6,0 % | 15 % |
| 40–50 m | +12 % | 24 % |

- Hauteur de caméra retrouvée : **1,073 m** (vraie : 1,069 m), soit 0,4 % d'erreur.
- Jusqu'à 30 m, la mesure suit la loi théorique à 0,25 px ; au-delà, la route rasante et peu texturée
  dégrade l'appariement. Sur des objets texturés (façades), les points vérifiés restent utiles jusqu'à 80 m.
- Temps de calcul : **≈ 40–55 ms par paire** à pleine résolution (CPU, OpenCV), environ 5× moins avec
  `downscale: 2`.

![Nuage de points stéréo vu de dessus](docs/nuage_dessus.png)

### 4.5 Comment l'améliorer

- **Allonger la base** : la portée à précision donnée est proportionnelle à $fB$. Passer de 20 à 50 cm
  multiplie la portée par 2,5 (au prix d'une zone aveugle proche plus grande).
- **Augmenter la résolution / la focale** : même effet sur $f$ (mais champ plus étroit et calcul plus lourd).
- **Stéréo par réseau de neurones** (RAFT-Stereo, CREStereo, FoundationStereo) : bien meilleure sur les
  zones sans texture et les reflets, sur GPU.
- **Fusion temporelle** : moyenner la profondeur d'un même point sur plusieurs images (ce que fait déjà la
  carte voxels du SLAM).
- Exploiter le GPU (`cv::cuda::StereoSGM`, VPI) pour dépasser 30 Hz.

## 5. Odométrie visuelle stéréo

Objectif : estimer le mouvement 6 DDL de la caméra entre deux instants à partir des images seules
([`visual_odometry.py`](src/stereovision/stereovision/visual_odometry.py)).

### 5.1 Points d'intérêt : les coins, pas les lignes

Les points sont détectés par **Good Features To Track** (Shi–Tomasi). Pour un pixel, la matrice de
structure (tenseur des gradients sur une fenêtre $W$) est

$$
M = \sum_{(x,y) \in W} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}, \qquad \text{score} = \lambda_{\min}(M)
$$

- les deux valeurs propres grandes : **coin**, localisable dans les deux directions ;
- une seule grande : **bord ou ligne** (marquage au sol, trottoir) ; on ne peut pas savoir où l'on est
  *le long* de la ligne (**problème d'ouverture**) ;
- les deux petites : zone uniforme (asphalte lisse).

Le détecteur garde donc les coins et **rejette volontairement les lignes** avec un plancher absolu
$\lambda_{\min} > 5 \cdot 10^{-4}$ : en simulation, les points posés sur les lignes de la route glissaient le
long de celles-ci et faussaient le mouvement. Les points sont répartis sur une **grille 8 × 6** (800 par
image-clé) pour couvrir toute l'image, ce qui conditionne bien le calcul de pose.

Chaque point reçoit sa profondeur stéréo (vérifiée par NCC, § 4.3) et devient un point 3D
$X = Z\,K^{-1}[u\ v\ 1]^\top$ dans le repère de l'**image-clé**.

### 5.2 Suivi : Lucas–Kanade pyramidal (KLT)

Plutôt que de décrire et d'apparier des descripteurs, chaque point est **suivi** d'une image à l'autre.
KLT cherche le déplacement $\mathbf{d}$ qui minimise l'écart photométrique sur une fenêtre 21 × 21 :

$$
\varepsilon(\mathbf{d}) = \sum_{\mathbf{x} \in W} \big[ I(\mathbf{x}) - J(\mathbf{x} + \mathbf{d}) \big]^2
\quad\Longrightarrow\quad M\,\Delta\mathbf{d} = \sum_{\mathbf{x} \in W} \nabla I \,\big[ I(\mathbf{x}) - J(\mathbf{x} + \mathbf{d}) \big]
$$

résolu par itérations de Gauss-Newton (c'est la même matrice $M$ que le détecteur : un bon coin est
précisément un point où ce système est bien conditionné). Une **pyramide de 4 niveaux** permet les grands
déplacements à haute vitesse, et la position initiale est **prédite** en projetant le point 3D avec la pose
extrapolée à vitesse constante.

**Contrôle aller-retour** : chaque point est re-suivi de l'image courante vers la précédente ; s'il ne
revient pas à moins de 1 px de son origine, il est rejeté.

### 5.3 Pose : PnP + RANSAC + Levenberg-Marquardt

On connaît des points 3D $X_i$ (repère de l'image-clé) et leurs observations 2D $\mathbf{u}_i$ dans l'image
courante. La pose $(R, t)$ minimise l'**erreur de reprojection** :

$$
(R^*, t^*) = \arg\min_{R,t} \sum_i \rho\Big( \big\lVert \mathbf{u}_i - \pi\big(K (R X_i + t)\big) \big\rVert^2 \Big),
\qquad \pi([x, y, z]^\top) = [x/z,\ y/z]^\top
$$

1. **RANSAC** : on tire 3 correspondances, on résout le problème minimal (**AP3P**), on compte les points
   dont l'erreur est < 1,5 px ; 150 tirages, on garde le meilleur ensemble (rejette les points mal suivis
   et les **objets en mouvement** : voitures, piétons) ;
2. **Levenberg-Marquardt** sur les inliers, avec la jacobienne analytique $J$ de la reprojection ;
3. **covariance** de la pose $\Sigma = \sigma^2 (J^\top J)^{-1}$ — indispensable pour la fusion.

La pose est mesurée **par rapport à l'image-clé** (et non d'image en image) : l'erreur ne s'accumule
qu'à chaque changement d'image-clé (quand moins de 40 % des points restent suivis, ou après 3 m / 10°).
Mouvements incohérents (> 60 m/s, > 150 °/s) rejetés.

### 5.4 Limites de la vision seule

L'odométrie visuelle dérive de **2 à 3 %** de la distance parcourue (voir § 8) : petites erreurs d'échelle
(précision stéréo à distance), passages pauvres en texture, virages rapides où les points sortent de
l'image. D'où la fusion avec l'IMU.

## 6. Fusion IMU + stéréo : ESKF et modèle du véhicule

La fusion ([`eskf.py`](src/stereovision/stereovision/eskf.py), [`imu_odom_node.py`](src/stereovision/stereovision/imu_odom_node.py))
combine trois sources complémentaires :

| Source | Fréquence | Forces | Faiblesses |
|--------|-----------|--------|------------|
| IMU (accéléromètre + gyromètre) | 240 Hz | très réactive, rotation très précise | dérive quadratique en position (double intégration, biais) |
| Odométrie visuelle | ~15–30 Hz | pas de dérive rapide, échelle métrique | bruitée, peut échouer (flou, peu de texture, objets mobiles) |
| **Modèle du véhicule** | à chaque pas | contraint la vitesse latérale et verticale | hypothèse d'adhérence (fausse en dérapage) |

### 6.1 Pourquoi un filtre à état d'erreur ?

L'état « nominal » (position $p$, vitesse $v$, orientation $R$, biais $b_a$, $b_g$) est intégré tel quel
avec l'IMU ; le filtre de Kalman n'estime que l'**erreur** $\delta x$, petite et proche de zéro. Cela évite
les singularités des angles d'Euler (l'erreur d'orientation $\delta\theta \in \mathbb{R}^3$ vit dans
l'espace tangent de SO(3)) et garde les linéarisations valides.

$$
\delta x = \big[\ \delta p,\ \delta v,\ \delta\theta,\ \delta b_a,\ \delta b_g,\ \delta p_c,\ \delta\theta_c\ \big] \in \mathbb{R}^{21}
$$

($p_c, R_c$ : **clone** de la pose à la dernière image, voir § 6.3.)

### 6.2 Prédiction (240 Hz)

$$
\begin{aligned}
R_{k+1} &= R_k \,\mathrm{Exp}\big((\omega_m - b_g)\,\Delta t\big) \\
v_{k+1} &= v_k + \big(R_k (a_m - b_a) + g\big)\,\Delta t \\
p_{k+1} &= p_k + v_k \Delta t + \tfrac12 \big(R_k (a_m - b_a) + g\big) \Delta t^2
\end{aligned}
\qquad
P_{k+1} = F_k P_k F_k^\top + G_k Q G_k^\top
$$

$Q$ vient des densités de bruit de l'IMU (bruit blanc et marches aléatoires des biais). Les échantillons
sont moyennés par 4 (240 → 60 Hz), ce qui annule la vibration à 120 Hz du solveur physique (§ 8.3).

### 6.3 Correction par l'odométrie visuelle : clonage stochastique

La VO mesure un **mouvement relatif** entre deux images, pas une pose absolue (qui dériverait). Pour
l'utiliser correctement, la pose au moment de l'image précédente est **clonée dans l'état** ; la mesure
s'écrit alors

$$
z = \Big( R_c^\top R,\ \ R_c^\top (p - p_c) \Big) \;\oplus\; \text{bruit } \mathcal{N}(0, \Sigma_{VO})
$$

et la mise à jour de Kalman classique ($K = P H^\top (H P H^\top + \Sigma)^{-1}$) tient compte des
corrélations entre la pose courante et la pose clonée. Chaque mesure passe un **test de Mahalanobis**
($\chi^2$ à 99,9 %) : les mesures aberrantes de la VO sont rejetées.

### 6.4 Le modèle dynamique du véhicule (contrainte non holonome)

C'est l'élément qui apporte le plus de précision. Une voiture qui adhère ne glisse **ni latéralement ni
verticalement** au centre de son **essieu arrière** (roues non directrices). La vitesse de ce point, à
partir de l'état :

$$
v_{\text{AR}} = R^\top v + \omega \times r_{\text{AR}}, \qquad r_{\text{AR}} = (-1{,}25;\ 0;\ 0{,}33) \text{ m dans base\_link}
$$

On impose, 20 fois par seconde, les pseudo-mesures

$$
v_{\text{AR},y} = c\, a_y \pm \sigma_{lat}, \qquad v_{\text{AR},z} = 0 \pm \sigma_{vert}
$$

(modèle **bicyclette cinématique avec glissement** : la petite vitesse latérale attendue croît avec
l'accélération latérale $a_y = v_x \omega_z$ ; $\sigma_{lat} = 0{,}1$ m/s, $\sigma_{vert} = 0{,}03$ m/s
pour le débattement de suspension). Ces paramètres ont été **identifiés sur la vérité terrain**.

Effets :
- la vitesse devient observable **entre** deux images, et même quand la vision est perdue ;
- le tangage et les biais de l'accéléromètre deviennent observables ;
- la dérive latérale de l'intégration IMU disparaît.

Compléments :
- **ZUPT** (*zero-velocity update*) à l'arrêt confirmé par la vision : vitesse et rotation nulles, ce qui recale les biais du gyromètre ;
- **chocs** (bordure, collision) : la dispersion des échantillons bruts au-delà de 8 m/s² est ajoutée au bruit de vitesse, pour que la vision reprenne la main ;
- un filtre **IMM** adhérence / dérapage est implémenté (`imm.py`), mais il est désactivé : il basculait à tort en « dérapage » dans les virages normaux.

### 6.5 Particularité de l'IMU simulée

L'accéléromètre d'Isaac Sim 5.1 renvoie $\frac{d}{dt}(R^\top v) + R^\top g$ au lieu de la force spécifique
$R^\top(a + g)$ d'un vrai capteur : il **manque le terme centripète** $\omega \times v_{corps}$ (0,8 m/s²
à 8 m/s dans un virage à 0,1 rad/s). L'ESKF le réintroduit (`accel_body_derivative: true` ; à mettre à
`false` avec un vrai capteur). La figure § 8.3 montre l'effet.

## 7. SLAM inspiré d'ORB-SLAM3

Le package [`slam`](src/slam/slam) reprend la structure d'ORB-SLAM3, adaptée à nos capteurs, en Python.

**Suivi.**
- Une image-clé est créée tous les 2 m ou 8° de mouvement mesuré par la fusion IMU + stéréo.
- On extrait des **points ORB** : coins FAST sur 8 niveaux d'échelle, avec un descripteur binaire BRIEF orienté de 256 bits.
- Leur profondeur stéréo est vérifiée par NCC.
- Les points de la carte locale sont projetés avec la pose prédite par l'odométrie, puis appariés par distance de Hamming et test du ratio.
- La pose est affinée par PnP + Levenberg-Marquardt. Si la vision contredit fortement l'odométrie, la prédiction odométrique est gardée.

**Cartographie locale : ajustement de faisceaux (BA) visuel-inertiel.** Sur une fenêtre de 10 images-clés,
on optimise conjointement les poses $T_k$ et les points $X_j$ :

$$
\min_{\{T_k\}, \{X_j\}} \; \sum_{k,j} \rho_{\text{Huber}}\Big( \big\lVert \mathbf{z}_{kj} - \pi_s(T_k, X_j) \big\rVert^2_{\Sigma_{kj}} \Big)
\;+\; \sum_{k} \Big\lVert \mathrm{Log}\big( \Delta T^{\text{odo}}_{k,k+1}{}^{-1}\; T_k^{-1} T_{k+1} \big) \Big\rVert^2_{\Sigma^{\text{odo}}_k}
$$

- le premier terme est l'erreur de reprojection **stéréo** $(u, v, u_{droite})$, pondérée selon l'échelle du point ORB ;
- le second regroupe les **facteurs odométriques** : les mouvements relatifs mesurés par la fusion IMU + stéréo, avec une incertitude qui croît avec la distance. C'est l'équivalent des contraintes inertielles du BA d'ORB-SLAM3 ; ils empêchent le BA de « tordre » la trajectoire là où la vision est pauvre ;
- la résolution se fait par Levenberg-Marquardt creux, avec des jacobiennes analytiques.

**Fermeture de boucle.**
- Reconnaissance de lieux par **sac de mots ORB** (TF-IDF, vocabulaire appris).
- Vérification géométrique PnP dans les deux sens. Seuls les points proches (< 20 m) sont utilisés, car les points lointains laissent une ambiguïté entre lacet et translation.
- Puis **optimisation du graphe de poses**, avec une perte de Cauchy robuste aux fausses boucles, et fusion des points de carte.

**Cartes.**
- **Nuage dense** en voxels de 20 cm, reconstruit avec les poses optimisées après chaque boucle.
- **Grille d'occupation 2D** (obstacles entre 0,3 et 2,5 m au-dessus de la route).
- Sauvegarde par le service `~/save_map`.

## 8. Résultats

Toutes les mesures sont faites par rapport à la **vérité terrain** du simulateur, qui n'est utilisée que
pour l'évaluation.

### 8.1 Carte construite par le SLAM

Carte 3D (voxels colorés) et grille d'occupation obtenues en roulant dans la ville, vues de dessus dans RViz :

![Carte construite par le SLAM visuel](docs/carte_slam_rviz.png)

### 8.2 Trajectoires sur une boucle de 624 m

Le SUV fait le tour d'un pâté de maisons (624 m en 100 s). Le bag est rejoué dans toute la
chaîne ; chaque estimation est alignée sur la vérité à son premier instant, puis laissée libre.

![Trajectoires et erreur](docs/trajectoires.png)

| Méthode | Erreur finale | Dérive (% de la distance) | ATE (RMS) | Erreur de cap finale |
|---------|---------------|---------------------------|-----------|----------------------|
| Odométrie visuelle stéréo seule | 15,0 m | 2,40 % | 6,95 m | −3,6° |
| **Fusion IMU + stéréo (ESKF + modèle véhicule)** | **8,2 m** | **1,32 %** | **4,04 m** | +2,2° |
| SLAM (BA local + facteurs odométriques) | 9,0 m | 1,44 % | 4,14 m | +2,7° |

- La fusion **divise par près de deux** l'erreur de la vision seule : l'IMU et le modèle du véhicule
  tiennent la vitesse et le cap dans les virages, où la VO décroche.
- Sur cette boucle, le SLAM n'apporte pas de gain : le véhicule revient sur **une autre voie**, la fermeture
  de boucle est (à juste titre) refusée, et sans boucle le SLAM ne peut que suivre l'odométrie. Son BA
  apporte en revanche un gain net au début du parcours (erreur réduite d'environ 35 % sur les 250 premiers mètres).
- Ce rejeu a tourné sur la même machine que le simulateur : la stéréo n'a traité que 90 % des paires
  (141 ms par paire). Sur un trajet en ville de 50 s rejoué hors ligne sans perte d'image, on avait mesuré
  VO 1,3–2,1 %, fusion 0,8–1,3 % et **SLAM ATE 1,37 m contre 2,61 m pour l'odométrie seule**. Une fermeture
  de boucle validée sur un repassage réel ramenait une dérive de 1,41 m / 3° à **moins de 4 cm**.

### 8.3 Précision de l'IMU par rapport à la vérité terrain

L'IMU simulée (240 Hz) a été comparée à l'accélération vraie, obtenue en dérivant deux fois la trajectoire
exacte du véhicule et exprimée dans le repère du capteur.

![Spectre de l'IMU et comparaison à la vérité](docs/imu_spectre_et_verite.png)

| Grandeur | Mesure | Commentaire |
|----------|--------|-------------|
| Gyromètre au repos | 0,004 rad/s par échantillon (≈ 3·10⁻⁴ rad/s/√Hz) | conforme à la spécification (2,4·10⁻⁴) |
| Cap après 624 m (gyro seul, en fusion) | ≈ 0,4° | gyromètre quasi parfait |
| Accéléromètre au repos, axes x / z | 0,03 m/s² | conforme |
| Accéléromètre au repos, axe latéral | 0,93 m/s² | vibration du solveur physique à 120 Hz, annulée par la moyenne de 4 échantillons |
| Erreur latérale en conduite (< 3 Hz), IMU brute | 2,29 m/s² (biais 0,84) | terme centripète $\omega \times v$ absent de l'IMU simulée |
| Erreur en conduite (< 3 Hz), IMU + $\omega \times v$ | **0,17 / 0,23 / 0,08 m/s²** (x / y / z) | modèle utilisé par l'ESKF |
| Raies parasites | 30, 60, 90, 120 Hz | cadence de rendu du simulateur (commande appliquée par à-coups) |

La dynamique utile du véhicule est **sous 5 Hz** (manœuvres < 2 Hz, suspension ≈ 5–6 Hz). Un filtre
passe-bas à 5 ou 15 Hz avant intégration a été testé : l'erreur de vitesse après 1 s d'intégration reste
la même (0,176 → 0,177 m/s), car l'intégration filtre déjà les vibrations rapides de moyenne nulle. Le
filtrage retenu est donc la seule moyenne de 4 échantillons, qui n'ajoute pas de retard par rapport aux
caméras.

### 8.4 Synthèse

| Bloc | Résultat principal |
|------|--------------------|
| Stéréo | profondeur à **0,7 % à 3 m**, **5–6 % à 15–30 m** ; 0,8–80 m ; 40–55 ms par paire |
| Odométrie visuelle | 2–2,4 % de dérive |
| Fusion IMU + stéréo + modèle véhicule | **0,8–1,3 %** de dérive, cap à quelques degrés après 600 m |
| SLAM | ATE réduit de ~50 % sur trajet urbain ; boucle validée → erreur < 4 cm au repassage |


## 9. Installation et utilisation

Prérequis : Ubuntu 22.04, ROS 2 Humble, Python 3.10, OpenCV ≥ 4.5 (avec `ximgproc`), NumPy, SciPy,
`ros-humble-ackermann-msgs` (pour `joystick_node`).

```bash
mkdir -p ~/slam_ws && cd ~/slam_ws
git clone git@github.com:zahro77/Slam_Visuelle.git .
colcon build --symlink-install
source install/setup.bash
```

Topics d'entrée attendus (modifiables dans `stereovision/config/stereo_calibration.yaml`) :
`/suv/stereo/{left,right}/image_raw`, `/suv/stereo/{left,right}/camera_info`, `/suv/imu/data_raw`, TF
statiques des capteurs.

```bash
# toute la chaîne (stéréo -> VO -> fusion IMU -> SLAM) + RViz
ros2 launch slam slam.launch.py
# sans comparaison à la vérité terrain
ros2 launch slam slam.launch.py evaluation:=false
# stéréovision et odométrie seules (ne PAS lancer en même temps que slam.launch.py)
ros2 launch stereovision stereovision.launch.py
# enregistrer la carte
ros2 service call /slam_node/save_map std_srvs/srv/Trigger
# conduite au clavier (flèches, P R N D S, Espace = urgence, L = limiteur 50/70/90 km/h)
ros2 run joystick_node suv_drive_gui
```

Tests (sans simulation) : `colcon test --packages-select stereovision slam joystick_node`.

```
src/
├── stereovision/   calibration, stéréo, odométrie visuelle, ESKF, évaluation
├── slam/           SLAM ORB stéréo-inertiel, BA, boucles, cartes
└── joystick_node/  interface de conduite Qt + modèle de transmission
docs/               figures de ce README
```

## 10. Limites et améliorations

- **Lignes** : seules les caractéristiques ponctuelles (coins) sont utilisées. Ajouter des **segments**
  (détecteur LSD + descripteur LBD, comme PL-SLAM / PL-VIO) exploiterait les marquages et bords de
  bâtiments, très présents en ville, au lieu de les rejeter.
- **Objets mobiles** : RANSAC rejette les voitures et piétons tant qu'ils sont minoritaires dans l'image ; une
  segmentation sémantique (masquer véhicules et piétons) rendrait la VO robuste en trafic dense.
- **Échelle** : la VO a une erreur d'échelle d'environ 1 % (précision stéréo à distance). Des **capteurs de
  vitesse de roue** (odométrie des roues) la corrigeraient directement dans l'ESKF.
- **Temps réel** : Python + CPU ; la stéréo (≈ 50 ms) et le SLAM gagneraient à passer en C++ / GPU.
- **Couplage serré** : la fusion est « faiblement couplée » (la VO fournit une pose). Un VIO serré
  (MSCKF, pré-intégration IMU dans le BA comme ORB-SLAM3 visuel-inertiel) utiliserait directement les
  points.
- **Calibration réelle** : en simulation les caméras sont parfaites ; avec de vraies SG5, il faudra calibrer
  intrinsèques, distorsion et extrinsèques caméra-IMU (Kalibr) — le code gère déjà la rectification.
