import serial
import time
from src.common.interfaces import ControllerInterface

class ArduinoSerialController(ControllerInterface):
    """
    Controlador de Hardware Real.
    Comunica-se com o Arduino via porta Serial (USB) enviando pacotes super leves.
    """
    def __init__(self, port: str = '/dev/ttyUSB0', baudrate: int = 115200):
        # NOTA: No Windows, a porta costuma ser 'COM3', 'COM4', etc.
        # No Linux, costuma ser '/dev/ttyUSB0' ou '/dev/ttyACM0'.
        try:
            self.ser = serial.Serial(port, baudrate, timeout=1)
            time.sleep(2) # O Arduino sempre reinicia ao abrir a conexão Serial, aguardamos ele acordar.
            print(f"[Hardware] Conectado ao Arduino na porta {port}")
        except serial.SerialException as e:
            print(f"[Aviso Hardware] Não foi possível conectar ao Arduino na porta {port}. Erro: {e}")
            self.ser = None
            
        self.last_command = None

    def _send_command(self, cmd: str):
        """Envia o caractere apenas se ele for diferente do anterior para não flodar o USB."""
        if self.ser and self.ser.is_open:
            if cmd != self.last_command:
                self.ser.write(cmd.encode('utf-8'))
                self.last_command = cmd

    def move_left(self):
        self._send_command('L')

    def move_right(self):
        self._send_command('R')

    def stop(self):
        self._send_command('S')
        
    def release(self):
        """Fecha a conexão com segurança."""
        if self.ser and self.ser.is_open:
            self.stop()
            self.ser.close()
            print("[Hardware] Conexão Serial com Arduino encerrada.")
