import logging
from typing import Any
import numpy as np
from .interfaces import CameraInterface, ControllerInterface

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MockCamera(CameraInterface):
    def __init__(self, video_path: str = None):
        self.video_path = video_path
        if self.video_path:
            logger.info(f"MockCamera initialized with video: {self.video_path}")
        else:
            logger.info("MockCamera initialized with placeholder visual.")

    def get_frame(self) -> Any:
        # Returns a black image as a placeholder
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def release(self) -> None:
        logger.info("MockCamera released.")

class MockController(ControllerInterface):
    def move_left(self) -> None:
        logger.info("Motor -> LEFT")

    def move_right(self) -> None:
        logger.info("Motor -> RIGHT")

    def stop(self) -> None:
        logger.info("Motor -> STOP")

    def send_command(self, cmd: str) -> None:
        logger.info(f"Motor -> CMD: {cmd}")
