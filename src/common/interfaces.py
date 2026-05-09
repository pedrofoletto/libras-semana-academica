from abc import ABC, abstractmethod
from typing import Any

class CameraInterface(ABC):
    @abstractmethod
    def get_frame(self) -> Any:
        pass

    @abstractmethod
    def release(self) -> None:
        pass

class ControllerInterface(ABC):
    @abstractmethod
    def move_left(self) -> None:
        pass

    @abstractmethod
    def move_right(self) -> None:
        pass

    @abstractmethod
    def stop(self) -> None:
        pass

    @abstractmethod
    def send_command(self, cmd: str) -> None:
        pass
