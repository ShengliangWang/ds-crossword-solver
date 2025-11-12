from grid_extractor import extract_grid
import cv2
from pathlib import Path

def test_grid_extraction():
    print("Démarrage du test...")
    
    # Création du dossier de sortie
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    print("Dossier de sortie créé")
    
    # Chemins des fichiers
    test_image = Path("src/raetsel.jpg")
    print(f"Chemin de l'image : {test_image.absolute()}")
    
    # Vérifier si le fichier existe
    if not test_image.exists():
        raise FileNotFoundError(f"Le fichier {test_image} n'existe pas")
    
    # Lecture de l'image originale
    original = cv2.imread(str(test_image))
    print(f"Chargement de l'image depuis : {test_image}")
    if original is None:
        raise FileNotFoundError("Impossible de charger l'image")
    else:
        print(f"Image chargée avec succès. Dimensions : {original.shape}")
    
    try:
        print("Tentative d'extraction de la grille...")
        # Extraction de la grille avec masque et indexation
        indexed_grid, coordinates, cell_info = extract_grid(test_image)
        print("Extraction réussie")
        
        if coordinates:
            print(f"Nombre de coordonnées trouvées : {len(coordinates)}")
        else:
            print("Aucune coordonnée trouvée")
            
        if cell_info:
            print(f"Nombre de cellules avec information : {len(cell_info)}")
        else:
            print("Aucune information de cellule trouvée")
        
        # Sauvegarde de la grille indexée
        output_path = output_dir / "indexed_grid.jpg"
        cv2.imwrite(str(output_path), indexed_grid)
        print(f"Grille indexée sauvegardée dans : {output_path}")
        
        # Afficher les informations
        print(f"\nNombre total de cellules : {len(coordinates)}")
        
        # Informations des cellules avec questions
        print("\nInformations des cellules avec questions :")
        for cell_id, info in cell_info.items():
            print(f"\nCellule {cell_id}:")
            print(f"  Question: {info['text']}")
            print(f"  Direction: {info['direction'].value}")
            print(f"  Longueur réponse: {info['answer_length']}")
            
            # Visualiser la direction sur l'image
            x1, y1 = coordinates[cell_id]['top_left']
            cv2.putText(indexed_grid, 
                       f"→ {info['direction'].value}", 
                       (x1 + 5, y1 + 30),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.3,
                       (255, 0, 0),
                       1)
        
        # Redimensionner pour l'affichage
        scale = 0.8
        width = int(original.shape[1] * scale)
        height = int(original.shape[0] * scale)
        dim = (width, height)
        
        original_resized = cv2.resize(original, dim)
        grid_resized = cv2.resize(indexed_grid, dim)
        
        # Affichage des images
        cv2.imshow('Image originale', original_resized)
        cv2.imshow('Grille indexée', grid_resized)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Erreur détaillée : {str(e)}")
        import traceback
        print("Traceback complet :")
        print(traceback.format_exc())

if __name__ == "__main__":
    test_grid_extraction()