import numpy as np
from collections import deque
from src.common.models import FrameData

class Preprocessor:
    """
    Processa os landmarks extraídos e os converte num array unidimensional
    padronizado para entrada em redes neurais (ex: LSTM, GRU).
    """
    def __init__(self):
        # Quantidade de valores esperados (número de landmarks * 3 coordenadas [x, y, z])
        # MediaPipe Holistic retorna: 33 pose, 468 face, 21 mão esq, 21 mão dir
        self.pose_len = 33 * 3
        self.face_len = 468 * 3
        self.lh_len = 21 * 3
        self.rh_len = 21 * 3
        self.total_features = self.pose_len + self.face_len + self.lh_len + self.rh_len

    def extract_keypoints(self, frame_data: FrameData) -> np.ndarray:
        """
        Achata e concatena todos os landmarks num único array NumPy.
        Os valores retornados pelo MediaPipe já são normalizados entre 0.0 e 1.0 (x e y).
        Se um conjunto de landmarks não for detectado, preenche com zeros.
        """
        pose = np.array(frame_data.pose_landmarks).flatten() if frame_data.pose_landmarks else np.zeros(self.pose_len)
        face = np.array(frame_data.face_landmarks).flatten() if frame_data.face_landmarks else np.zeros(self.face_len)
        lh = np.array(frame_data.left_hand_landmarks).flatten() if frame_data.left_hand_landmarks else np.zeros(self.lh_len)
        rh = np.array(frame_data.right_hand_landmarks).flatten() if frame_data.right_hand_landmarks else np.zeros(self.rh_len)
        
        # O array final terá tamanho 1629 (99 + 1404 + 63 + 63)
        return np.concatenate([pose, face, lh, rh])


class SlidingWindow:
    """
    Mantém um histórico (janela deslizante) dos últimos N frames processados.
    Ideal para agrupar as features no formato (timesteps, features) exigido 
    por modelos sequenciais para tradução de sinais contínuos.
    """
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        # deque com maxlen descarta o item mais antigo automaticamente ao inserir um novo
        self.buffer = deque(maxlen=window_size)

    def add_frame(self, keypoints: np.ndarray):
        """
        Adiciona os keypoints extraídos de 1 frame ao final da fila.
        """
        self.buffer.append(keypoints)

    def is_ready(self) -> bool:
        """
        Retorna True se já temos frames suficientes para uma predição.
        """
        return len(self.buffer) == self.window_size

    def get_sequence(self) -> np.ndarray:
        """
        Retorna a sequência inteira como um array NumPy 2D.
        Formato: (window_size, numero_de_features) -> ex: (30, 1629)
        """
        if not self.is_ready():
            raise ValueError(f"O buffer ainda não atingiu o tamanho {self.window_size}.")
        return np.array(self.buffer)
        
    def clear(self):
        """Limpa o histórico de frames."""
        self.buffer.clear()
