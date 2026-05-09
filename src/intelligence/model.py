import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking, Input

class SignLanguageModel:
    """
    Arquitetura de Inteligência Artificial Especializada em Libras.
    Utiliza Redes Neurais Recorrentes (LSTM) para entender a sequência de 
    movimentos das mãos e expressões faciais ao longo do tempo.
    """
    def __init__(self, num_classes: int = 1366, max_frames: int = 100, feature_size: int = 1530):
        self.num_classes = num_classes
        self.max_frames = max_frames
        self.feature_size = feature_size
        self.model = self._build_model()

    def _build_model(self) -> Sequential:
        model = Sequential([
            # Entrada: (Número de frames fixo, Quantidade de Pontos Espaciais)
            Input(shape=(self.max_frames, self.feature_size)),
            
            # Masking: Essa camada é o grande truque. Como vídeos têm tamanhos diferentes,
            # nós preenchemos os vídeos mais curtos com zeros (Padding). Essa camada 
            # avisa a LSTM para ignorar magicamente todos os zeros inseridos.
            Masking(mask_value=0.0),
            
            # LSTM 1: Absorve os padrões temporais pesados iniciais
            LSTM(256, return_sequences=True, activation='tanh'),
            Dropout(0.3), # Previne que a rede "decore" quem é o Articulador (Overfitting)
            
            # LSTM 2: Refina a memória do movimento completo do sinal
            LSTM(128, return_sequences=False, activation='tanh'),
            Dropout(0.3),
            
            # Camada Densa: Reduz a dimensionalidade da memória extraída
            Dense(128, activation='relu'),
            
            # Camada de Saída: 1366 neurônios (um pra cada sinal) usando Softmax
            # (Softmax faz as saídas virarem porcentagens que somam 100%)
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Otimizador padrão da indústria e função de perda para múltiplas classes
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def get_model(self) -> Sequential:
        return self.model
