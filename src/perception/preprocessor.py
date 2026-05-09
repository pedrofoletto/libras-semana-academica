import numpy as np
from src.common.models import FrameData

class DataPreprocessor:
    """
    Pré-processamento focado na normalização espacial global.
    Utiliza uma ÚNICA âncora (o nariz) para tudo, garantindo que a rede
    saiba exatamente onde a mão está em relação ao rosto.
    """
    def __init__(self, tracking_deadzone: float = 0.15):
        self.deadzone = tracking_deadzone

    def _normalize_to_anchor(self, landmarks, anchor: np.ndarray, expected_points: int) -> np.ndarray:
        if not landmarks:
            return np.zeros(expected_points * 3)
            
        normalized = []
        for lm in landmarks:
            # Subtrai o ponto âncora de todas as coordenadas
            rel_coords = np.array(lm) - anchor
            normalized.extend(rel_coords)
        return np.array(normalized)

    def process_for_inference(self, frame_data: FrameData) -> np.ndarray:
        """
        Gera um array de 1530 features.
        A inovação aqui é ancorar TODOS os pontos (Face, Mão Esq, Mão Dir)
        ao Nariz da pessoa. Isso preserva a "Altura" e "Posição" da mão
        (ex: Mão na testa vs Mão na barriga), que é vital para a Libras.
        """
        # Define o Nariz da Pose como a âncora absoluta (0, 0, 0)
        if frame_data.pose_landmarks:
            anchor = np.array(frame_data.pose_landmarks[0])
        elif frame_data.face_landmarks:
            anchor = np.array(frame_data.face_landmarks[1])
        else:
            anchor = np.array([0.5, 0.5, 0.0]) # Fallback center

        face = self._normalize_to_anchor(frame_data.face_landmarks, anchor, 468)
        lh = self._normalize_to_anchor(frame_data.left_hand_landmarks, anchor, 21)
        rh = self._normalize_to_anchor(frame_data.right_hand_landmarks, anchor, 21)
        
        return np.concatenate([face, lh, rh])

    def calculate_tracking_error(self, frame_data: FrameData) -> str:
        """
        Avalia o ponto central da pessoa (nariz) e retorna a direção para o motor:
        'L' (Esquerda), 'R' (Direita) ou 'S' (Parado/Stop).
        """
        if not frame_data.pose_landmarks:
            return 'S'
            
        nose_x = frame_data.pose_landmarks[0][0]
        error = 0.5 - nose_x
        
        if abs(error) <= self.deadzone:
            return 'S'
        elif error > 0:
            return 'L'
        else:
            return 'R'
