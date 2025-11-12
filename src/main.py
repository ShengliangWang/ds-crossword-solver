import cv2
import numpy as np
import pytesseract
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1️⃣ CONFIGURATION
# ---------------------------------------------------------

# Si tu es sur Windows, décommente et adapte cette ligne :
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


IMAGE_PATH = "src\\raetsel.jpg"  # mets ici le nom de ton image

# ---------------------------------------------------------
# 2️⃣ CHARGEMENT ET PRÉTRAITEMENT
# ---------------------------------------------------------

# Charger l'image
img = cv2.imread(IMAGE_PATH)

if img is None:
    raise FileNotFoundError(f"❌ Impossible de charger {IMAGE_PATH}")

# Conversion en niveaux de gris
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Appliquer un seuillage adaptatif (meilleur pour documents)
thresh = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
)

# Afficher l'image seuillée
plt.figure(figsize=(10, 8))
plt.imshow(thresh, cmap='gray')
plt.title("Image après seuillage")
plt.show()

# ---------------------------------------------------------
# 3️⃣ DÉTECTION DE LA GRILLE
# ---------------------------------------------------------

horizontal = thresh.copy()
vertical = thresh.copy()

cols = horizontal.shape[1]
horizontal_size = cols // 30
horizontalStructure = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_size, 1))
horizontal = cv2.erode(horizontal, horizontalStructure)
horizontal = cv2.dilate(horizontal, horizontalStructure)

rows = vertical.shape[0]
vertical_size = rows // 30
verticalStructure = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_size))
vertical = cv2.erode(vertical, verticalStructure)
vertical = cv2.dilate(vertical, verticalStructure)

# Combinaison
grid = cv2.addWeighted(horizontal, 0.5, vertical, 0.5, 0.0)

plt.figure(figsize=(10, 8))
plt.imshow(grid, cmap='gray')
plt.title("Grille détectée")
plt.show()

# ---------------------------------------------------------
# 4️⃣ OCR - RECONNAISSANCE DE TEXTE
# ---------------------------------------------------------

custom_config = r'--oem 3 --psm 6 -l deu'
text = pytesseract.image_to_string(gray, config=custom_config)

print("🧩 Texte extrait :\n")
print(text)

# ---------------------------------------------------------
# 5️⃣ SAUVEGARDE (optionnelle)
# ---------------------------------------------------------
cv2.imwrite("processed_grid.png", grid)
print("\n✅ Grille et texte extraits avec succès !")
