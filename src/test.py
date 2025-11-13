from grid_extractor import extract_grid
import cv2
from pathlib import Path

def test_grid_extraction():
    print("Starting test...")
    
    # Create output folder
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    print("Output folder created")
    
    # File paths
    test_image = Path("Test Image/raetsel.jpg")
    print(f"Image path: {test_image.absolute()}")
    
    # Check if file exists
    if not test_image.exists():
        raise FileNotFoundError(f"File {test_image} does not exist")
    
    # Read original image
    original = cv2.imread(str(test_image))
    print(f"Loading image from: {test_image}")
    if original is None:
        raise FileNotFoundError("Unable to load image")
    else:
        print(f"Image loaded successfully. Dimensions: {original.shape}")
    
    try:
        print("Attempting grid extraction...")
        # Extract grid with mask and indexing
        indexed_grid, coordinates, cell_info = extract_grid(test_image)
        print("Extraction successful")
        
        if coordinates:
            print(f"Number of coordinates found: {len(coordinates)}")
        else:
            print("No coordinates found")
            
        if cell_info:
            print(f"Number of cells with information: {len(cell_info)}")
        else:
            print("No cell information found")
        
        # Save indexed grid
        output_path = output_dir / "indexed_grid.jpg"
        cv2.imwrite(str(output_path), indexed_grid)
        print(f"Indexed grid saved in: {output_path}")
        
        # Display information
        print(f"\nTotal number of cells: {len(coordinates)}")
        
        # Information about cells with questions
        print("\nInformation about cells with questions:")
        for cell_id, info in cell_info.items():
            print(f"\nCell {cell_id}:")
            print(f"  Question: {info['text']}")
            print(f"  Direction: {info['direction'].value}")
            print(f"  Answer length: {info['answer_length']}")
            
            # Visualize direction on image
            x1, y1 = coordinates[cell_id]['top_left']
            cv2.putText(indexed_grid, 
                       f"→ {info['direction'].value}", 
                       (x1 + 5, y1 + 30),
                       cv2.FONT_HERSHEY_SIMPLEX,
                       0.3,
                       (255, 0, 0),
                       1)
        
        # Resize for display
        scale = 0.8
        width = int(original.shape[1] * scale)
        height = int(original.shape[0] * scale)
        dim = (width, height)
        
        original_resized = cv2.resize(original, dim)
        grid_resized = cv2.resize(indexed_grid, dim)
        
        # Display images
        cv2.imshow('Original image', original_resized)
        cv2.imshow('Indexed grid', grid_resized)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Detailed error: {str(e)}")
        import traceback
        print("Complete traceback:")
        print(traceback.format_exc())

if __name__ == "__main__":
    test_grid_extraction()