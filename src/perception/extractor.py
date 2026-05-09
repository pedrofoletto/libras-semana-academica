import cv2
import mediapipe as mp
from src.common.models import FrameData

class LandmarkExtractor:
    """
    Utiliza o MediaPipe Holistic para extrair simultaneamente
    landmarks do rosto, mãos e pose do corpo.
    """
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=0 # Nível 0: Muito mais leve e rápido (custa pouquíssima precisão)
        )

    def process_frame(self, frame, draw_landmarks=False) -> FrameData:
        """
        Processa um frame BGR e retorna os landmarks encontrados.
        Se draw_landmarks for True, os landmarks são desenhados diretamente no frame retornado.
        """
        # MediaPipe precisa que a imagem esteja em RGB
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        
        # Faz a inferência
        results = self.holistic.process(image_rgb)
        
        image_rgb.flags.writeable = True
        
        # Se for para desenhar, desenhamos no frame original (BGR)
        annotated_frame = frame.copy() if draw_landmarks else frame
        
        if draw_landmarks:
            self._draw_on_frame(annotated_frame, results)

        # Monta o objeto de dados
        frame_data = FrameData(frame=annotated_frame)
        
        # Extrai os landmarks, se existirem
        if results.face_landmarks:
            frame_data.face_landmarks = [(lm.x, lm.y, lm.z) for lm in results.face_landmarks.landmark]
            
        if results.left_hand_landmarks:
            frame_data.left_hand_landmarks = [(lm.x, lm.y, lm.z) for lm in results.left_hand_landmarks.landmark]
            
        if results.right_hand_landmarks:
            frame_data.right_hand_landmarks = [(lm.x, lm.y, lm.z) for lm in results.right_hand_landmarks.landmark]
            
        if results.pose_landmarks:
            frame_data.pose_landmarks = [(lm.x, lm.y, lm.z) for lm in results.pose_landmarks.landmark]
            
        return frame_data

    def _draw_on_frame(self, frame, results):
        """
        Método auxiliar para desenhar os landmarks do MediaPipe no frame BGR.
        """
        # Desenha a malha do rosto
        self.mp_drawing.draw_landmarks(
            frame,
            results.face_landmarks,
            self.mp_holistic.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        
        # Desenha pose
        self.mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            self.mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
        )
        
        # Desenha a mão esquerda
        self.mp_drawing.draw_landmarks(
            frame,
            results.left_hand_landmarks,
            self.mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=self.mp_drawing_styles.get_default_hand_connections_style()
        )
        
        # Desenha a mão direita
        self.mp_drawing.draw_landmarks(
            frame,
            results.right_hand_landmarks,
            self.mp_holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=self.mp_drawing_styles.get_default_hand_connections_style()
        )

    def release(self):
        """Libera os recursos do MediaPipe."""
        self.holistic.close()
