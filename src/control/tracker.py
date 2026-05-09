from src.common.interfaces import ControllerInterface
from src.control.pid import PIDController
from src.common.models import FrameData

class VisualTracker:
    """
    Coordena a leitura visual e dispara os comandos para o Arduino
    através da ControllerInterface, aplicando as correções do PID.
    """
    def __init__(self, controller: ControllerInterface, kp=1.5, ki=0.1, kd=0.05):
        self.controller = controller
        
        # O setpoint é 0.5 (meio exato da tela). A coordenada X do MediaPipe vai de 0.0 a 1.0.
        self.pid = PIDController(kp, ki, kd, setpoint=0.5)
        
        # Dead Zone (Zona Morta) de 5% (0.05) para evitar que o servo fique tremendo 
        # o tempo todo por causa de micro-movimentos imperceptíveis da pessoa.
        self.dead_zone = 0.05 

    def update(self, frame_data: FrameData):
        """
        Verifica os landmarks atuais para saber onde o usuário está
        e manda mover a câmera se necessário.
        """
        # Se não há pontos de pose detectados, para o motor por segurança
        if not frame_data.pose_landmarks:
            self.controller.stop()
            self.pid.reset()  # Reseta o PID para evitar tranco quando voltar
            return
            
        # O ponto de referência é o Nariz (landmark 0 da Pose no MediaPipe)
        # O índice [0] é o X.
        nose_x = frame_data.pose_landmarks[0][0]
        
        # Salva o erro no frame de dados para logging ou para exibir na tela
        error = self.pid.setpoint - nose_x
        frame_data.center_error = error
        
        # Se a pessoa está dentro da tolerância do centro, manda parar
        if abs(error) < self.dead_zone:
            self.controller.stop()
            return

        # Computa a potência do sinal baseada no PID
        control_signal = self.pid.compute(nose_x)
        
        # Dispara o comando para o hardware abstrato (Interface)
        # Mais tarde, na classe do Arduino, você pode mapear o `control_signal` 
        # (que carrega a magnitude) para a velocidade ou variação de ângulo do servo.
        if control_signal > 0:
            # Sinal positivo: a pessoa está na metade esquerda (nose_x < 0.5)
            # Como temos flip na câmera, movemos à esquerda física
            self.controller.move_left()
        else:
            # Sinal negativo: a pessoa está na metade direita
            self.controller.move_right()
