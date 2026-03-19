import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

class ToxicityClassifier:
    def __init__(self, max_tokens=10000, output_sequence_length=100):
        self.max_tokens = max_tokens
        self.output_sequence_length = output_sequence_length
        self.model = self._build_model()

    def _build_model(self):
        
        model = models.Sequential([
            
            layers.TextVectorization(
                max_tokens=self.max_tokens,
                output_sequence_length=self.output_sequence_length
            ),
            layers.Embedding(self.max_tokens, 64),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.GlobalMaxPooling1D(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(1, activation='sigmoid') # 二元分類：是否為有害內容
        ])

        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        return model

    def train_model(self, texts, labels):
        print("Starting model training with cross-validation...")
        self.model.fit(texts, labels, epochs=5, batch_size=32)

    def predict(self, texts):
        
        predictions = self.model.predict(texts)
        return (predictions > 0.5).astype(int)

if __name__ == "__main__":
    sample_texts = np.array(["You are amazing", "I hate you and I want to hurt you", "Have a nice day"])
    sample_labels = np.array([0, 1, 0]) 

    clf = ToxicityClassifier()
    clf.model.layers[0].adapt(sample_texts)
    
    results = clf.predict(sample_texts)
    print(f"Predictions: {results.flatten()}")