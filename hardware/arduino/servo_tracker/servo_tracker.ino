/*
  V-Libras Vision Tracker - Firmware do Arduino
  Este código roda no microcontrolador (ex: Arduino Uno) e recebe 
  comandos via USB da nossa IA em Python para movimentar a câmera.
*/

#include <Servo.h>

Servo trackerServo;

// Pinos e Configurações Iniciais
const int SERVO_PIN = 9;      // Pino PWM onde o Servo está conectado
int servoPos = 90;            // Inicia centralizado (0 a 180 graus)
const int STEP_SIZE = 1;      // Quantos graus pular por ciclo (velocidade suave)
const int UPDATE_DELAY = 15;  // Velocidade de giro (ms)

// Variável que guarda o estado atual de movimento
char currentCommand = 'S'; 

void setup() {
  // Iniciamos a comunicação serial BEM RÁPIDA (115200 bps) para zero delay com o Python
  Serial.begin(115200);
  
  trackerServo.attach(SERVO_PIN);
  trackerServo.write(servoPos);
}

void loop() {
  // 1. Lemos se a IA (Python) mandou alguma letra nova (L, R ou S)
  if (Serial.available() > 0) {
    char incomingByte = Serial.read();
    if (incomingByte == 'L' || incomingByte == 'R' || incomingByte == 'S') {
      currentCommand = incomingByte;
    }
  }
  
  // 2. Executamos o movimento continuamente com base no último comando da IA
  if (currentCommand == 'L') {
    // Se a IA mandou Esquerda, incrementamos o grau
    // (Dependendo de como você pregar o servo na mesa, você pode precisar inverter o + com o - aqui)
    servoPos += STEP_SIZE;
    if (servoPos > 180) servoPos = 180; // Trava física
    
    trackerServo.write(servoPos);
    delay(UPDATE_DELAY);
    
  } 
  else if (currentCommand == 'R') {
    // Se a IA mandou Direita, decrementamos o grau
    servoPos -= STEP_SIZE;
    if (servoPos < 0) servoPos = 0; // Trava física
    
    trackerServo.write(servoPos);
    delay(UPDATE_DELAY);
    
  }
  else {
    // currentCommand == 'S' (Stop/Deadzone)
    // O motor fica cravado na posição atual para não tremer
    delay(UPDATE_DELAY);
  }
}
