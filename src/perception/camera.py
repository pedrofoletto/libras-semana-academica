import cv2
import logging
from src.common.interfaces import CameraInterface

logger = logging.getLogger(__name__)

class OpenCVCamera(CameraInterface):
    def __init__(self, camera_id: int = 0):
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            logger.error(f"Não foi possível abrir a câmera com ID: {camera_id}")
            raise RuntimeError("Câmera não encontrada ou ocupada por outro aplicativo.")
            
    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            logger.warning("Falha ao capturar o frame da câmera.")
            return None
        return frame

    def release(self):
        self.cap.release()
