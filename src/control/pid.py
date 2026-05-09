import time

class PIDController:
    """
    Controlador Proporcional, Integral e Derivativo.
    Responsável por calcular o ajuste necessário para suavizar o
    movimento do motor do Arduino, evitando movimentos bruscos.
    """
    def __init__(self, kp: float, ki: float, kd: float, setpoint: float = 0.5):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()
        
    def compute(self, current_value: float) -> float:
        """
        Recebe o valor atual (ex: coordenada X do rosto na tela) e 
        retorna a magnitude de esforço necessário para o atuador.
        """
        current_time = time.time()
        dt = current_time - self.last_time
        
        # Evita divisão por zero se a chamada for extremamente rápida
        if dt <= 0.0:
            dt = 1e-16
            
        error = self.setpoint - current_value
        
        # Integral (acúmulo de erro no tempo para corrigir distorções paradas)
        self.integral += error * dt
        
        # Derivada (taxa de variação para suavizar o movimento e evitar oscilações)
        derivative = (error - self.previous_error) / dt
        
        # Equação do PID
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        
        self.previous_error = error
        self.last_time = current_time
        
        return output
        
    def reset(self):
        """Zera os acumuladores de tempo e erro (útil caso o rastreio seja perdido)."""
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()
