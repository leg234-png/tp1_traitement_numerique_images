# Documentation TP OpenCV - Traitement d'Images et Transformée de Fourier 2D

## Table des matières
1. [Installation et imports](#installation-et-imports)
2. [Partie 1 : Fonctions OpenCV](#partie-1-fonctions-opencv)
3. [Partie 2 : NumPy et Traitement d'Images](#partie-2-numpy-et-traitement-dimages)
4. [Partie 3 : Matplotlib pour Visualisation](#partie-3-matplotlib-pour-visualisation)
5. [Partie 4 : Transformée de Fourier](#partie-4-transformée-de-fourier)
6. [Partie 5 : Acquisition Vidéo](#partie-5-acquisition-vidéo)
7. [Exemples de Code Complets](#exemples-de-code-complets)

---

## Installation et imports

### Installation des bibliothèques
```bash
pip install opencv-python numpy matplotlib scipy
```

### Imports nécessaires
```python
import cv2                          # OpenCV pour traitement d'images
import numpy as np                  # NumPy pour calculs numériques
import matplotlib.pyplot as plt     # Matplotlib pour visualisation
from numpy import fft               # Module FFT pour transformée de Fourier
```

---

## Partie 1 : Fonctions OpenCV

### 1.1 Lecture d'images

#### `cv2.imread(filename, flags)`
Lit une image depuis un fichier.

**Paramètres :**
- `filename` : chemin du fichier image (str)
- `flags` : mode de lecture
  - `cv2.IMREAD_COLOR` ou `1` : image en couleur (BGR), par défaut
  - `cv2.IMREAD_GRAYSCALE` ou `0` : image en niveaux de gris
  - `cv2.IMREAD_UNCHANGED` ou `-1` : image avec canal alpha

**Retour :** array NumPy contenant l'image

**Exemple :**
```python
# Lecture en niveaux de gris
img_gray = cv2.imread('voilier_oies_blanches.jpg', cv2.IMREAD_GRAYSCALE)

# Ou en utilisant la valeur numérique
img_gray = cv2.imread('voilier_oies_blanches.jpg', 0)

# Lecture en couleur
img_color = cv2.imread('image.jpg', cv2.IMREAD_COLOR)
```

**Note importante :** OpenCV lit les images en BGR et non RGB !

---

#### `cv2.cvtColor(src, code)`
Convertit une image d'un espace colorimétrique à un autre.

**Paramètres :**
- `src` : image source
- `code` : code de conversion
  - `cv2.COLOR_BGR2GRAY` : BGR vers niveaux de gris
  - `cv2.COLOR_BGR2RGB` : BGR vers RGB
  - `cv2.COLOR_GRAY2BGR` : gris vers BGR
  - `cv2.COLOR_HSV2BGR` : HSV vers BGR

**Exemple :**
```python
# Lire image en couleur puis convertir en gris
img_color = cv2.imread('image.jpg')
img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
```

---

### 1.2 Affichage d'images avec OpenCV

#### `cv2.namedWindow(winname, flags)`
Crée une fenêtre pour affichage.

**Paramètres :**
- `winname` : nom de la fenêtre (str)
- `flags` : type de fenêtre
  - `cv2.WINDOW_NORMAL` : fenêtre redimensionnable
  - `cv2.WINDOW_AUTOSIZE` : taille automatique (défaut)

**Exemple :**
```python
cv2.namedWindow('Mon Image', cv2.WINDOW_NORMAL)
```

---

#### `cv2.imshow(winname, mat)`
Affiche une image dans une fenêtre.

**Paramètres :**
- `winname` : nom de la fenêtre
- `mat` : image à afficher (array NumPy)

**Exemple :**
```python
cv2.imshow('Image', img)
```

---

#### `cv2.waitKey(delay)`
Attend l'appui d'une touche pendant un certain temps.

**Paramètres :**
- `delay` : temps d'attente en millisecondes
  - `0` : attend indéfiniment jusqu'à appui sur une touche
  - `> 0` : attend le nombre de ms spécifié

**Retour :** Code ASCII de la touche pressée, ou -1 si aucune touche

**Exemple :**
```python
# Attendre indéfiniment
key = cv2.waitKey(0)

# Attendre 1 seconde
key = cv2.waitKey(1000)

# Vérifier quelle touche a été pressée
if key == 27:  # ESC
    print("Touche Echap pressée")
elif key == ord('q'):  # Touche 'q'
    print("Touche q pressée")
```

**Codes de touches utiles :**
- ESC : 27
- Entrée : 13
- Espace : 32
- 'a' à 'z' : utiliser `ord('a')` à `ord('z')`

---

#### `cv2.destroyWindow(winname)`
Ferme une fenêtre spécifique.

**Paramètre :**
- `winname` : nom de la fenêtre à fermer

**Exemple :**
```python
cv2.destroyWindow('Mon Image')
```

---

#### `cv2.destroyAllWindows()`
Ferme toutes les fenêtres OpenCV.

**Exemple :**
```python
cv2.destroyAllWindows()
```

---

### 1.3 Sauvegarde d'images

#### `cv2.imwrite(filename, img)`
Enregistre une image dans un fichier.

**Paramètres :**
- `filename` : nom du fichier de sortie
- `img` : image à sauvegarder

**Retour :** True si succès, False sinon

**Exemple :**
```python
success = cv2.imwrite('output.jpg', img)
if success:
    print("Image sauvegardée avec succès")
```

---

## Partie 2 : NumPy et Traitement d'Images

### 2.1 Propriétés des images (arrays NumPy)

#### Attributs d'un array NumPy

**`.shape`** : Dimensions de l'array
```python
img = cv2.imread('image.jpg', 0)
hauteur, largeur = img.shape
print(f"Dimensions : {largeur} x {hauteur} pixels")

# Pour une image couleur
img_color = cv2.imread('image.jpg')
hauteur, largeur, canaux = img_color.shape
```

**`.dtype`** : Type de données
```python
print(f"Type : {img.dtype}")  # Ex: uint8, float64
```

**`.itemsize`** : Taille en octets d'un élément
```python
print(f"Quantification : {img.itemsize} octets par pixel")
```

**`.ndim`** : Nombre de dimensions
```python
print(f"Nombre de dimensions : {img.ndim}")  # 2 pour gris, 3 pour couleur
```

**`.size`** : Nombre total d'éléments
```python
print(f"Nombre total de pixels : {img.size}")
```

---

### 2.2 Fonctions NumPy utiles

#### `np.abs(array)`
Calcule la valeur absolue (ou module pour complexes).

**Exemple :**
```python
# Calcul du spectre d'amplitude
fft_result = np.fft.fft2(img)
amplitude = np.abs(fft_result)
```

---

#### `np.log(array)` et `np.log2(array)`
Calcule le logarithme naturel ou en base 2.

**Exemple :**
```python
# Pour améliorer la visualisation du spectre
amplitude_log = np.log2(1 + amplitude)
```

---

#### `np.max(array)` et `np.min(array)`
Trouve le maximum et minimum.

**Exemple :**
```python
val_max = np.max(img)
val_min = np.min(img)
print(f"Valeurs : min={val_min}, max={val_max}")
```

---

#### `np.zeros(shape, dtype)`
Crée un array rempli de zéros.

**Exemple :**
```python
img_vide = np.zeros((512, 512), dtype=np.uint8)
```

---

#### `np.ones(shape, dtype)`
Crée un array rempli de uns.

**Exemple :**
```python
masque = np.ones((100, 100), dtype=np.uint8) * 255
```

---

## Partie 3 : Matplotlib pour Visualisation

### 3.1 Affichage d'images

#### `plt.imshow(img, cmap, vmin, vmax)`
Affiche une image.

**Paramètres :**
- `img` : image à afficher
- `cmap` : carte de couleurs
  - `'gray'` : niveaux de gris
  - `'jet'`, `'viridis'`, `'hot'` : cartes colorées
- `vmin`, `vmax` : valeurs min/max pour l'échelle

**Exemple :**
```python
# Image en niveaux de gris
plt.imshow(img, cmap='gray')

# Spectre avec colormap 'hot'
plt.imshow(spectrum, cmap='hot')

# Avec échelle personnalisée
plt.imshow(img, cmap='gray', vmin=0, vmax=255)
```

**Note importante :** Matplotlib affiche les images en RGB, pas en BGR comme OpenCV !

---

#### `plt.colorbar()`
Ajoute une barre de couleurs pour l'échelle.

**Exemple :**
```python
plt.imshow(spectrum, cmap='jet')
plt.colorbar()
```

---

### 3.2 Annotations et mise en forme

#### `plt.title(label)`
Ajoute un titre.

**Exemple :**
```python
plt.title('Image originale')
plt.title('Spectre d\'amplitude (log)', fontsize=14)
```

---

#### `plt.xlabel(label)` et `plt.ylabel(label)`
Ajoute des étiquettes aux axes.

**Exemple :**
```python
plt.xlabel('Fréquence spatiale u')
plt.ylabel('Fréquence spatiale v')
```

---

#### `plt.axis(option)`
Contrôle l'affichage des axes.

**Options :**
- `'off'` : masque les axes
- `'on'` : affiche les axes
- `'tight'` : ajuste les limites aux données

**Exemple :**
```python
plt.axis('off')  # Masquer les axes pour une image
```

---

### 3.3 Sous-graphiques

#### `plt.subplot(nrows, ncols, index)`
Crée une grille de sous-graphiques.

**Paramètres :**
- `nrows` : nombre de lignes
- `ncols` : nombre de colonnes
- `index` : position (commence à 1)

**Exemple :**
```python
# Créer une grille 2x2
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.imshow(img1, cmap='gray')
plt.title('Image 1')

plt.subplot(2, 2, 2)
plt.imshow(img2, cmap='gray')
plt.title('Image 2')

plt.subplot(2, 2, 3)
plt.imshow(spectrum1, cmap='hot')
plt.title('Spectre 1')

plt.subplot(2, 2, 4)
plt.imshow(spectrum2, cmap='hot')
plt.title('Spectre 2')

plt.tight_layout()  # Ajuste l'espacement
plt.show()
```

---

#### `plt.figure(figsize)`
Crée une nouvelle figure.

**Exemple :**
```python
plt.figure(figsize=(10, 8))  # Largeur=10, Hauteur=8 pouces
```

---

#### `plt.show()`
Affiche toutes les figures créées.

**Exemple :**
```python
plt.show()
```

---

#### `plt.savefig(filename, dpi, bbox_inches)`
Sauvegarde la figure.

**Exemple :**
```python
plt.savefig('resultat.png', dpi=300, bbox_inches='tight')
```

---

## Partie 4 : Transformée de Fourier

### 4.1 Calcul de la FFT 2D

#### `np.fft.fft2(array, s)`
Calcule la transformée de Fourier discrète 2D.

**Paramètres :**
- `array` : image d'entrée
- `s` : taille de sortie (tuple), optionnel pour zero-padding

**Retour :** Array complexe contenant la FFT

**Exemple :**
```python
# FFT de taille égale à l'image
fft_result = np.fft.fft2(img)

# FFT avec zero-padding (interpolation fréquentielle)
fft_result = np.fft.fft2(img, s=(1024, 1024))
```

**Explication :** 
- La FFT transforme l'image du domaine spatial au domaine fréquentiel
- Le résultat est un array de nombres complexes
- Chaque point représente une fréquence spatiale

---

#### `np.fft.ifft2(array)`
Calcule la transformée de Fourier inverse 2D.

**Exemple :**
```python
# Reconstruction de l'image
img_reconstructed = np.fft.ifft2(fft_result)
img_reconstructed = np.real(img_reconstructed)  # Partie réelle
```

---

### 4.2 Manipulation du spectre

#### `np.fft.fftshift(array)`
Centre le spectre de fréquences (déplace les basses fréquences au centre).

**Exemple :**
```python
# Centrer le spectre pour visualisation
fft_result = np.fft.fft2(img)
fft_centered = np.fft.fftshift(fft_result)

# Calculer spectre centré
amplitude_centered = np.abs(fft_centered)
```

**Explication :**
- Sans `fftshift` : fréquence 0 en haut à gauche, fréquences de -0.5 à 0.5
- Avec `fftshift` : fréquence 0 au centre, meilleure visualisation

---

#### `np.fft.ifftshift(array)`
Inverse l'opération de `fftshift`.

**Exemple :**
```python
# Après modification du spectre centré
fft_modified = np.fft.ifftshift(fft_centered_modified)
img_result = np.fft.ifft2(fft_modified)
```

---

### 4.3 Calcul du spectre d'amplitude

Le **spectre d'amplitude** se calcule comme le module de la FFT :

```python
# Étape 1 : Calculer la FFT
fft_result = np.fft.fft2(img)

# Étape 2 : Calculer le module (amplitude)
amplitude = np.abs(fft_result)

# Étape 3 : Visualisation avec échelle logarithmique
amplitude_log = np.log2(1 + amplitude)

# Affichage
plt.imshow(amplitude_log, cmap='hot')
plt.colorbar()
plt.title('Spectre d\'amplitude (échelle log)')
plt.show()
```

**Pourquoi l'échelle logarithmique ?**
- Le spectre a une très grande dynamique
- Les basses fréquences dominent
- `log2(1 + |F(u,v)|)` compresse l'échelle pour voir tous les détails

---

### 4.4 Fréquences spatiales

**Qu'est-ce qu'une fréquence spatiale ?**
- Fréquence de variation de l'intensité dans l'image
- `u` : fréquence horizontale
- `v` : fréquence verticale
- Unité : cycles par pixel

**Plage de fréquences :**
- FFT non centrée : `u, v ∈ [0, 1[`
- FFT centrée : `u, v ∈ [-0.5, 0.5[`

**Interprétation :**
- Centre (0, 0) : basses fréquences (variations lentes, contenu moyen)
- Périphérie : hautes fréquences (contours, détails, bruit)
- Directions : orientation des structures dans l'image

---

### 4.5 Zero-padding (interpolation fréquentielle)

**Principe :** Calculer la FFT sur plus de points que l'image d'origine.

```python
# Image 512x512, FFT sur 1024x1024
fft_result = np.fft.fft2(img, s=(1024, 1024))
```

**Effet :**
- Spectre plus lisse visuellement
- Interpolation des valeurs fréquentielles
- Pas d'information supplémentaire ajoutée
- Meilleure visualisation

---

## Partie 5 : Acquisition Vidéo

### 5.1 Capture vidéo

#### `cv2.VideoCapture(index)`
Ouvre un flux vidéo (webcam ou fichier).

**Paramètres :**
- `index` : 
  - `0` : webcam par défaut
  - `1, 2, ...` : autres webcams
  - `'fichier.mp4'` : fichier vidéo

**Exemple :**
```python
# Ouvrir la webcam
cap = cv2.VideoCapture(0)

# Vérifier si l'ouverture a réussi
if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam")
    exit()
```

---

#### `cap.read()`
Lit une frame du flux vidéo.

**Retour :** Tuple `(ret, frame)`
- `ret` : booléen (True si lecture réussie)
- `frame` : image capturée (array NumPy)

**Exemple :**
```python
ret, frame = cap.read()
if ret:
    cv2.imshow('Frame', frame)
else:
    print("Erreur de lecture")
```

---

#### `cap.release()`
Libère la ressource vidéo.

**Exemple :**
```python
cap.release()
cv2.destroyAllWindows()
```

---

#### `cap.get(propId)` et `cap.set(propId, value)`
Obtient ou définit les propriétés de la capture.

**Propriétés utiles :**
- `cv2.CAP_PROP_FRAME_WIDTH` : largeur
- `cv2.CAP_PROP_FRAME_HEIGHT` : hauteur
- `cv2.CAP_PROP_FPS` : frames par seconde

**Exemple :**
```python
# Obtenir propriétés
largeur = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
hauteur = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = cap.get(cv2.CAP_PROP_FPS)

# Définir résolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
```

---

### 5.2 Enregistrement vidéo

#### `cv2.VideoWriter_fourcc(*code)`
Définit le codec vidéo (4 caractères).

**Codecs courants :**
- `'XVID'` : codec Xvid (AVI)
- `'MJPG'` : Motion JPEG
- `'X264'` : H.264 (MP4)
- `'mp4v'` : MPEG-4

**Exemple :**
```python
fourcc = cv2.VideoWriter_fourcc(*'XVID')
# ou
fourcc = cv2.VideoWriter_fourcc('X', 'V', 'I', 'D')
```

---

#### `cv2.VideoWriter(filename, fourcc, fps, frameSize)`
Crée un objet pour écrire une vidéo.

**Paramètres :**
- `filename` : nom du fichier de sortie
- `fourcc` : codec (de VideoWriter_fourcc)
- `fps` : frames par seconde
- `frameSize` : taille des frames (largeur, hauteur)

**Exemple :**
```python
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (640, 480))
```

---

#### `out.write(frame)`
Écrit une frame dans la vidéo.

**Exemple :**
```python
ret, frame = cap.read()
if ret:
    out.write(frame)
```

---

#### `out.release()`
Finalise et ferme le fichier vidéo.

**Exemple :**
```python
out.release()
```

---

## Exemples de Code Complets

### Exemple 1 : Lecture et affichage d'une image

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Lecture de l'image en niveaux de gris
img = cv2.imread('voilier_oies_blanches.jpg', cv2.IMREAD_GRAYSCALE)

# Afficher les informations
print("=== Informations sur l'image ===")
hauteur, largeur = img.shape
print(f"Dimensions : {largeur} x {hauteur} pixels")
print(f"Quantification : {img.itemsize} octets par pixel")
print(f"Type : {img.dtype}")
print(f"Nombre de dimensions : {img.ndim}")

# Affichage avec OpenCV
cv2.namedWindow('Image - OpenCV', cv2.WINDOW_NORMAL)
cv2.imshow('Image - OpenCV', img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Affichage avec Matplotlib
plt.figure(figsize=(10, 8))
plt.imshow(img, cmap='gray')
plt.title('Voilier et oies blanches')
plt.xlabel('Largeur (pixels)')
plt.ylabel('Hauteur (pixels)')
plt.colorbar()
plt.show()
```

---

### Exemple 2 : Transformée de Fourier et spectre d'amplitude

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Lire l'image
img = cv2.imread('bibliotheque.jpg', cv2.IMREAD_GRAYSCALE)

# Calculer la FFT
fft_result = np.fft.fft2(img)

# Spectre non centré (u, v ∈ [0, 1[)
amplitude = np.abs(fft_result)
amplitude_log = np.log2(1 + amplitude)

# Spectre centré (u, v ∈ [-0.5, 0.5[)
fft_centered = np.fft.fftshift(fft_result)
amplitude_centered = np.abs(fft_centered)
amplitude_centered_log = np.log2(1 + amplitude_centered)

# Affichage comparatif
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Image originale')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(amplitude_log, cmap='hot')
plt.title('Spectre non centré\n(u, v ∈ [0, 1[)')
plt.xlabel('Fréquence u')
plt.ylabel('Fréquence v')
plt.colorbar()

plt.subplot(1, 3, 3)
plt.imshow(amplitude_centered_log, cmap='hot')
plt.title('Spectre centré\n(u, v ∈ [-0.5, 0.5[)')
plt.xlabel('Fréquence u')
plt.ylabel('Fréquence v')
plt.colorbar()

plt.tight_layout()
plt.show()
```

---

### Exemple 3 : Zero-padding (interpolation fréquentielle)

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Lire l'image
img = cv2.imread('bibliotheque.jpg', cv2.IMREAD_GRAYSCALE)

print(f"Taille de l'image : {img.shape}")

# FFT avec zero-padding sur 1024x1024 points
fft_padded = np.fft.fft2(img, s=(1024, 1024))
fft_padded_centered = np.fft.fftshift(fft_padded)
amplitude_padded = np.abs(fft_padded_centered)
amplitude_padded_log = np.log2(1 + amplitude_padded)

# Affichage
plt.figure(figsize=(10, 8))
plt.imshow(amplitude_padded_log, cmap='hot')
plt.title('Spectre avec zero-padding (1024x1024 points)')
plt.xlabel('Fréquence u')
plt.ylabel('Fréquence v')
plt.colorbar()
plt.show()

print("Le spectre est plus lisse grâce à l'interpolation fréquentielle")
```

---

### Exemple 4 : Comparaison de spectres (D1.tif vs D4.tif)

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Lire les images
d1 = cv2.imread('D1.tif', cv2.IMREAD_GRAYSCALE)
d4 = cv2.imread('D4.tif', cv2.IMREAD_GRAYSCALE)

# Calculer les FFT centrées
fft_d1 = np.fft.fftshift(np.fft.fft2(d1))
fft_d4 = np.fft.fftshift(np.fft.fft2(d4))

# Spectres d'amplitude
amp_d1 = np.log2(1 + np.abs(fft_d1))
amp_d4 = np.log2(1 + np.abs(fft_d4))

# Affichage
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(d1, cmap='gray')
plt.title('D1 - Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(amp_d1, cmap='hot')
plt.title('D1 - Spectre')
plt.colorbar()

plt.subplot(2, 2, 3)
plt.imshow(d4, cmap='gray')
plt.title('D4 - Image')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(amp_d4, cmap='hot')
plt.title('D4 - Spectre')
plt.colorbar()

plt.tight_layout()
plt.show()
```

---

### Exemple 5 : Acquisition webcam avec sauvegarde d'images

```python
import cv2

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam")
    exit()

print("=== Contrôles ===")
print("ESC : quitter")
print("ESPACE : sauvegarder une image")

frame_count = 0

while True:
    # Lire une frame
    ret, frame = cap.read()
    
    if not ret:
        print("Erreur de lecture")
        break
    
    # Afficher la frame
    cv2.imshow('Webcam', frame)
    
    # Attendre appui touche (1 ms)
    key = cv2.waitKey(1) & 0xFF
    
    # ESC : quitter
    if key == 27:
        print("Sortie...")
        break
    
    # ESPACE : sauvegarder
    elif key == 32:
        frame_count += 1
        filename = f'fra{frame_count}.png'
        cv2.imwrite(filename, frame)
        print(f"Image sauvegardée : {filename}")

# Libérer les ressources
cap.release()
cv2.destroyAllWindows()

print(f"Total d'images sauvegardées : {frame_count}")
```

---

### Exemple 6 : Enregistrement d'un flux vidéo

```python
import cv2

# Ouvrir la webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam")
    exit()

# Obtenir les propriétés de la webcam
largeur = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Si fps non défini, utiliser 20.0 par défaut
if fps == 0:
    fps = 20

print(f"Résolution : {largeur}x{hauteur}")
print(f"FPS : {fps}")

# Définir le codec et créer l'objet VideoWriter
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output.avi', fourcc, fps, (largeur, hauteur))

print("=== Enregistrement en cours ===")
print("Appuyez sur ESC pour arrêter")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Erreur de lecture")
        break
    
    # Écrire la frame dans le fichier
    out.write(frame)
    
    # Afficher la frame
    cv2.imshow('Enregistrement...', frame)
    
    # ESC pour arrêter
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Libérer les ressources
cap.release()
out.release()
cv2.destroyAllWindows()

print("Vidéo sauvegardée : output.avi")
```

---

### Exemple 7 : Programme complet avec gestion d'erreurs

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

def afficher_infos_image(img, nom="Image"):
    """Affiche les informations d'une image"""
    print(f"\n=== Informations : {nom} ===")
    if len(img.shape) == 2:
        hauteur, largeur = img.shape
        print(f"Dimensions : {largeur} x {hauteur} pixels")
    else:
        hauteur, largeur, canaux = img.shape
        print(f"Dimensions : {largeur} x {hauteur} x {canaux}")
    
    print(f"Type : {img.dtype}")
    print(f"Quantification : {img.itemsize} octets/pixel")
    print(f"Valeur min : {np.min(img)}, max : {np.max(img)}")

def calculer_spectre(img, centrer=True, zero_padding=None):
    """
    Calcule le spectre d'amplitude d'une image
    
    Args:
        img: image en niveaux de gris
        centrer: si True, centre le spectre
        zero_padding: tuple (H, W) pour taille FFT, None pour taille image
    
    Returns:
        spectre d'amplitude en échelle log
    """
    # Calculer FFT
    if zero_padding:
        fft_result = np.fft.fft2(img, s=zero_padding)
    else:
        fft_result = np.fft.fft2(img)
    
    # Centrer si demandé
    if centrer:
        fft_result = np.fft.fftshift(fft_result)
    
    # Calculer amplitude
    amplitude = np.abs(fft_result)
    amplitude_log = np.log2(1 + amplitude)
    
    return amplitude_log

def main():
    # Lire l'image
    nom_fichier = 'bibliotheque.jpg'
    img = cv2.imread(nom_fichier, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        print(f"Erreur : impossible de lire {nom_fichier}")
        return
    
    # Afficher infos
    afficher_infos_image(img, nom_fichier)
    
    # Calculer spectres
    spectre_non_centre = calculer_spectre(img, centrer=False)
    spectre_centre = calculer_spectre(img, centrer=True)
    spectre_padded = calculer_spectre(img, centrer=True, zero_padding=(1024, 1024))
    
    # Visualisation
    plt.figure(figsize=(16, 10))
    
    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('Image originale')
    plt.axis('off')
    
    plt.subplot(2, 2, 2)
    plt.imshow(spectre_non_centre, cmap='hot')
    plt.title('Spectre non centré')
    plt.colorbar()
    
    plt.subplot(2, 2, 3)
    plt.imshow(spectre_centre, cmap='hot')
    plt.title('Spectre centré')
    plt.colorbar()
    
    plt.subplot(2, 2, 4)
    plt.imshow(spectre_padded, cmap='hot')
    plt.title('Spectre avec zero-padding (1024x1024)')
    plt.colorbar()
    
    plt.tight_layout()
    plt.savefig('analyse_fourier.png', dpi=150)
    plt.show()
    
    print("\nAnalyse terminée. Figure sauvegardée : analyse_fourier.png")

if __name__ == "__main__":
    main()
```

---

## Conseils et Astuces

### Différence OpenCV vs Matplotlib

**OpenCV :**
- Images en BGR (Bleu, Vert, Rouge)
- Valeurs uint8 (0-255) par défaut
- Affichage avec fenêtres système

**Matplotlib :**
- Images en RGB (Rouge, Vert, Bleu)
- Normalise automatiquement les valeurs
- Affichage dans environnement Python

**Conversion BGR → RGB :**
```python
img_bgr = cv2.imread('image.jpg')
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
```

---

### Gestion des types de données

```python
# uint8 : 0-255
img_uint8 = np.array([[0, 128, 255]], dtype=np.uint8)

# float64 : 0.0-1.0 (pour calculs)
img_float = img_uint8.astype(np.float64) / 255.0

# Retour en uint8
img_result = (img_float * 255).astype(np.uint8)
```

---

### Normalisation pour affichage

```python
# Normaliser entre 0 et 255
img_norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

# Ou avec NumPy
img_norm = ((img - img.min()) / (img.max() - img.min()) * 255).astype(np.uint8)
```

---

### Interprétation du spectre de Fourier

**Caractéristiques spatiales → Caractéristiques fréquentielles :**

| Image | Spectre |
|-------|---------|
| Motif horizontal | Lignes verticales dans spectre |
| Motif vertical | Lignes horizontales dans spectre |
| Motif périodique | Pics symétriques |
| Contours nets | Hautes fréquences fortes |
| Zones uniformes | Basses fréquences dominantes |
| Rotation de θ° | Rotation de θ° |

---

### Debugging

```python
# Vérifier si image chargée
if img is None:
    print("Erreur de chargement")
    
# Vérifier dimensions
print(f"Shape: {img.shape}")
print(f"Type: {img.dtype}")

# Vérifier plage de valeurs
print(f"Min: {np.min(img)}, Max: {np.max(img)}")

# Afficher un pixel
print(f"Pixel (0,0): {img[0, 0]}")
```

---

## Ressources supplémentaires

### Documentation officielle
- **OpenCV** : https://docs.opencv.org/
- **NumPy** : https://numpy.org/doc/
- **Matplotlib** : https://matplotlib.org/stable/index.html
- **SciPy** : https://docs.scipy.org/doc/scipy/

### Tutoriels OpenCV-Python
- https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html

### Transformée de Fourier
- https://numpy.org/doc/stable/reference/routines.fft.html

---

**Bon travail sur votre TP !** 🎓

