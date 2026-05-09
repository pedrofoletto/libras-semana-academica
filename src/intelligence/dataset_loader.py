import pandas as pd
import os
from typing import List, Tuple

class DatasetLoader:
    """
    Classe utilitária para ler a estrutura do V-Librasil.
    Filtra automaticamente os vídeos quebrados listados no error.csv.
    """
    def __init__(self, dataset_path: str = "data/v-librasil"):
        self.dataset_path = dataset_path
        self.annotations_path = os.path.join(dataset_path, "annotations.csv")
        self.errors_path = os.path.join(dataset_path, "error.csv")
        self.videos_dir = os.path.join(dataset_path, "videos")
        
        self.df_valid = None

    def load_metadata(self) -> pd.DataFrame:
        """
        Lê annotations.csv e error.csv, cruza os dados para remover os 
        vídeos ausentes/corrompidos, e salva em um DataFrame limpo.
        """
        if not os.path.exists(self.annotations_path):
            raise FileNotFoundError(f"Arquivo de anotações não encontrado em: {self.annotations_path}")
            
        df_annotations = pd.read_csv(self.annotations_path)
        
        # Filtra os erros, cruzando as IDs caso error.csv exista e não esteja vazio
        if os.path.exists(self.errors_path) and os.path.getsize(self.errors_path) > 0:
            df_errors = pd.read_csv(self.errors_path)
            if 'video_id' in df_errors.columns:
                # Mantém apenas os registros cujo video_id NÃO está na lista de erros
                df_valid = df_annotations[~df_annotations['video_id'].isin(df_errors['video_id'])]
            else:
                df_valid = df_annotations
        else:
            df_valid = df_annotations
            
        self.df_valid = df_valid
        return self.df_valid

    def get_video_paths_and_labels(self) -> List[Tuple[str, str]]:
        """
        Retorna uma lista contendo (caminho_do_video, nome_do_sinal).
        Esta função alimentará o loop de extração do MediaPipe mais tarde.
        """
        if self.df_valid is None:
            self.load_metadata()
            
        dataset_items = []
        for _, row in self.df_valid.iterrows():
            video_name = row['video_name'] 
            label = row['class']
            
            full_path = os.path.join(self.videos_dir, video_name)
            
            # Só adiciona se o vídeo físico realmente existir na pasta
            if os.path.exists(full_path):
                dataset_items.append((full_path, label))
                
        return dataset_items
        
    def get_classes(self) -> List[str]:
        """Retorna a lista de todos os sinais únicos que sobreviveram à filtragem."""
        if self.df_valid is None:
            self.load_metadata()
        return sorted(self.df_valid['class'].unique().tolist())
