import cv2
import sys
import os

# Garante que as importações do pacote 'src' funcionem se rodarmos direto da pasta raiz
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.perception.camera import OpenCVCamera
from src.perception.extractor import LandmarkExtractor
from src.intelligence.preprocessor import Preprocessor, SlidingWindow
from src.control.tracker import VisualTracker
from src.common.mocks import MockController

def main():
    print("Iniciando a câmera... Pressione 'q' na janela do vídeo para sair.")
    
    try:
        camera = OpenCVCamera(camera_id=0)
    except RuntimeError as e:
        print(f"Erro: {e}")
        return

    # Instanciando módulos de Visão e IA
    extractor = LandmarkExtractor()
    preprocessor = Preprocessor()
    window = SlidingWindow(window_size=30)
    
    # Instanciando módulos de Controle (Usando MockController simulado)
    controller = MockController()
    tracker = VisualTracker(controller=controller)

    while True:
        frame = camera.get_frame()
        if frame is None:
            break
            
        # Inverte o frame horizontalmente para ficar como um espelho
        frame = cv2.flip(frame, 1)

        # 1. VISÃO: Extrai os pontos (Face, Mãos e Corpo)
        frame_data = extractor.process_frame(frame, draw_landmarks=True)

        # 2. CONTROLE (Arduino/PID): Avalia onde o usuário está e dispara o Mock
        tracker.update(frame_data)

        # 3. INTELIGÊNCIA (IA): Prepara os dados para o LSTM (Janela Deslizante)
        keypoints = preprocessor.extract_keypoints(frame_data)
        window.add_frame(keypoints)

        # --- Apenas para feedback visual na tela ---
        
        # Status da Janela da IA
        if window.is_ready():
            seq = window.get_sequence()
            cv2.putText(frame_data.frame, f"IA Pronta: {seq.shape}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame_data.frame, f"IA Acumulando: {len(window.buffer)}/30", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                        
        # Erro de rastreamento do PID (para calibrar o motor futuramente)
        cv2.putText(frame_data.frame, f"Erro PID (Centro): {frame_data.center_error:.3f}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Exibe a imagem final
        cv2.imshow("Teste do Tracker - Libras", frame_data.frame)

        # Aguarda 1ms; se 'q' for pressionado, encerra o loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Limpeza
    camera.release()
    extractor.release()
    cv2.destroyAllWindows()
    print("Programa encerrado com sucesso.")

if __name__ == "__main__":
    main()
