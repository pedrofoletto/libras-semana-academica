import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Garante que as pastas do projeto sejam encontradas
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.intelligence.model import SignLanguageModel

MAX_FRAMES = 100
FEATURE_SIZE = 1530
FEATURES_DIR = "data/features"

def load_dataset():
    """
    Varre a pasta de features, carregando todas as matrizes .npy geradas
    e guardando em memória (a nossa RAM deve dar conta perfeitamente).
    """
    print("Iniciando a mineração das matrizes .npy...")
    X, y = [], []
    
    classes = sorted(os.listdir(FEATURES_DIR))
    if not classes:
        raise ValueError("Nenhuma feature encontrada. A extração falhou?")
        
    for label in classes:
        class_dir = os.path.join(FEATURES_DIR, label)
        if not os.path.isdir(class_dir): 
            continue
            
        for npy_file in os.listdir(class_dir):
            if npy_file.endswith('.npy'):
                path = os.path.join(class_dir, npy_file)
                try:
                    sequence = np.load(path)
                    X.append(sequence)
                    y.append(label)
                except Exception as e:
                    print(f"Erro ao carregar matriz de {path}: {e}")

    print(f"Total de sequências (vídeos) carregados em memória: {len(X)}")
    return X, y

def main():
    X_raw, y_raw = load_dataset()
    
    print(f"Alinhando dados temporais (Padding para {MAX_FRAMES} frames)...")
    # pad_sequences garante que um vídeo de 30 frames vire 100 frames adicionando zeros no final.
    # se o vídeo tiver 120 frames, ele corta (trunca) para 100.
    X_padded = pad_sequences(X_raw, maxlen=MAX_FRAMES, dtype='float32', padding='post', truncating='post')
    
    print("Traduzindo o nome dos Sinais para números (Codificação)...")
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y_raw)
    y_categorical = to_categorical(y_encoded) # One-Hot Encoding puro
    
    # Salva esse "Dicionário" no disco. Precisaremos dele na hora que a câmera do robô
    # inferir algo, para podermos converter o "Número 530" de volta para a palavra "Abacaxi".
    np.save('data/classes.npy', encoder.classes_)
    num_classes = len(encoder.classes_)
    print(f"Tamanho Oficial do Vocabulário (Classes): {num_classes}")
    
    # Separa 80% dos dados para a rede Estudar, e 20% para a Prova (Validação)
    X_train, X_test, y_train, y_test = train_test_split(X_padded, y_categorical, test_size=0.2, random_state=42)
    
    print("\nInstanciando o cérebro (Arquitetura LSTM)...")
    sl_model = SignLanguageModel(num_classes=num_classes, max_frames=MAX_FRAMES, feature_size=FEATURE_SIZE)
    model = sl_model.get_model()
    model.summary()
    
    # Callback poderoso: Ele salva o modelo na sua máquina SEMPRE que a precisão aumentar.
    # O EarlyStopping desliga tudo caso a rede pare de aprender por 15 gerações seguidas.
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint('vlibras_lstm.keras', save_best_only=True, monitor='val_accuracy', mode='max'),
        tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)
    ]
    
    print("\n--- INICIANDO TREINAMENTO ---")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100, # A LSTM vai repassar o dataset 100 vezes tentando memorizar as regras
        batch_size=32,
        callbacks=callbacks
    )
    
    print("\nTreinamento Finalizado! O Cérebro V-Libras foi salvo como 'vlibras_lstm.keras'")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
    main()
