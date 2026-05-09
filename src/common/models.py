from dataclasses import dataclass, field
from typing import Any, List, Tuple

@dataclass
class FrameData:
    """
    Data class para transportar coordenadas dos landmarks e 
    erro de centralização entre os módulos.
    """
    frame: Any  # A imagem processada ou original
    face_landmarks: List[Tuple[float, float, float]] = field(default_factory=list)
    left_hand_landmarks: List[Tuple[float, float, float]] = field(default_factory=list)
    right_hand_landmarks: List[Tuple[float, float, float]] = field(default_factory=list)
    pose_landmarks: List[Tuple[float, float, float]] = field(default_factory=list)
    center_error: float = 0.0  # Erro de centralização para o tracking
