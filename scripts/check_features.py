import cv2
import numpy as np
import glob

def visualize_npy(npy_path):
    print(f"\n--- Reproduzindo Arquivo: {npy_path} ---")
    data = np.load(npy_path) # Shape: (frames, 1530)
    
    height, width = 800, 800
    
    for frame_idx in range(data.shape[0]):
        img = np.zeros((height, width, 3), dtype=np.uint8)
        frame_data = data[frame_idx]
        
        face_flat = frame_data[0:1404]
        lh_flat = frame_data[1404:1467]
        rh_flat = frame_data[1467:1530]
        
        SCALE = 400
        # Ponto de Âncora Absoluto na tela (o Nariz ficará fixo aqui)
        ANCHOR_X = width // 2
        ANCHOR_Y = 250
        
        def draw_points(flat_array, color):
            for i in range(0, len(flat_array), 3):
                x = int(flat_array[i] * SCALE) + ANCHOR_X
                y = int(flat_array[i+1] * SCALE) + ANCHOR_Y
                
                # Pula os zeros absolutos (quando a mão não foi detectada)
                if flat_array[i] == 0.0 and flat_array[i+1] == 0.0:
                    continue 
                
                cv2.circle(img, (x, y), 2, color, -1)

        # Desenha todos respeitando a mesma âncora
        draw_points(face_flat, (255, 255, 0)) # Rosto
        draw_points(lh_flat, (0, 255, 0))     # Mão Esquerda
        draw_points(rh_flat, (0, 0, 255))     # Mão Direita
        
        cv2.putText(img, f"Frame: {frame_idx}/{data.shape[0]}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(img, "O Nariz eh o ponto (0,0) Absoluto agora", (20, 750), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        cv2.imshow("Sanity Check: Como a IA 'enxerga' Libras", img)
        
        key = cv2.waitKey(60) & 0xFF 
        if key == ord('q'):
            return False
        elif key == ord('n'):
            return True
            
    return True

def main():
    folder = "data/features"
    if len(sys.argv) > 1:
        folder = sys.argv[1]
        
    search_path = f"{folder}/**/*.npy"
    files = glob.glob(search_path, recursive=True)
    
    if not files:
        print(f"A pasta '{folder}' parece vazia.")
        return
        
    for f in files:
        if not visualize_npy(f):
            break
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
