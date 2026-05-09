import os
# Suprime todos os avisos do FFmpeg e OpenCV (o erro do swscaler)
os.environ['OPENCV_LOG_LEVEL'] = 'SILENT'
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import sys
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Garante acesso à pasta src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.intelligence.dataset_loader import DatasetLoader
from src.perception.extractor import LandmarkExtractor
from src.perception.preprocessor import DataPreprocessor

def process_video(args):
    """
    Função independente para extrair features de 1 único vídeo.
    Feita dessa forma para podermos rodá-la em paralelo em vários núcleos da CPU.
    """
    video_path, label, output_dir = args
    video_filename = os.path.basename(video_path)
    video_name = os.path.splitext(video_filename)[0]
    
    class_dir = os.path.join(output_dir, label)
    save_path = os.path.join(class_dir, f"{video_name}.npy")
    
    # Pula se já existir
    if os.path.exists(save_path):
        return True
        
    os.makedirs(class_dir, exist_ok=True)
    
    # É OBRIGATÓRIO instanciar o MediaPipe dentro da função quando usamos Multiprocessing,
    # pois o modelo em C++ por trás dele não pode ser compartilhado entre processos paralelos.
    extractor = LandmarkExtractor()
    preprocessor = DataPreprocessor()
    
    cap = cv2.VideoCapture(video_path)
    frames_features = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # OTIMIZAÇÃO MASSIVA: Reduz a resolução (1080p -> 540p)
        # Ao multiplicar os dois lados por 0.5, a área do vídeo cai em 4x.
        # O MediaPipe roda infinitamente mais rápido em vídeos menores!
        frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        
        frame_data = extractor.process_frame(frame, draw_landmarks=False)
        features = preprocessor.process_for_inference(frame_data)
        frames_features.append(features)
        
    cap.release()
    extractor.release()
    
    if len(frames_features) > 0:
        np.save(save_path, np.array(frames_features))
        
    return True

def main():
    dataset_dir = "data/v-librasil"
    output_dir = "data/features"
    
    print("Carregando e filtrando metadados do dataset...")
    loader = DatasetLoader(dataset_path=dataset_dir)
    items = loader.get_video_paths_and_labels()
    
    if not items:
        print("Nenhum vídeo válido encontrado. Verifique se a pasta 'data/v-librasil' possui os arquivos corretos.")
        return
        
    print(f"Total de vídeos para extração: {len(items)}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepara a lista de pacotes de trabalho (tuplas)
    process_args = [(path, label, output_dir) for path, label in items]
    
    # Usa quase todos os núcleos do seu processador (deixa 1 livre pra você conseguir mexer no PC)
    max_workers = max(1, os.cpu_count() - 1)
    print(f"Iniciando extração paralela usando {max_workers} núcleos da CPU. Segure firme!")
    
    # Cria o pool de processos paralelos
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Dispara todos os trabalhos
        futures = [executor.submit(process_video, arg) for arg in process_args]
        
        # O tqdm vai consumindo os trabalhos conforme eles terminam e atualiza a barra
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Extraindo em Paralelo"):
            pass

    print("\nExtração finalizada com sucesso! Todos os NumPy arrays estão em 'data/features/'.")

if __name__ == "__main__":
    main()
