import numpy as np
import librosa


class BowelSoundClassifier:
    def __init__(self, model, sr=44100):
        """
        Initialize classifier with a pre-trained model.
        """
        self.model = model
        self.sr = sr

    def extract_features(self, y, sr):
        """
        Extract log-mel spectrogram features.
        """
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=16,  # Changed from 64 to 16 to match model input shape
            n_fft=1024,
            hop_length=256
        )
        log_mel = librosa.power_to_db(mel, ref=np.max)

        # Transpose to (time, features)
        return log_mel.T

    def build_sequences(self, X_frames, seq_len=9):
        """
        Build sequences for CRNN input.
        """
        if len(X_frames) < seq_len:
            return None

        sequences = []
        for i in range(len(X_frames) - seq_len + 1):
            seq = X_frames[i:i + seq_len]
            sequences.append(seq)

        X_seq = np.array(sequences)

        # Add channel dimension
        X_seq = X_seq[..., np.newaxis]
        return X_seq

    def predict(self, y, sr):
        """
        Full pipeline: feature extraction → sequence building → prediction.
        Returns predicted_class, probability
        """
        X_frames = self.extract_features(y, sr)
        X_seq = self.build_sequences(X_frames)

        if X_seq is None:
            return None, None

        preds = self.model.predict(X_seq)

        # Average predictions
        prob = float(np.mean(preds))

        predicted_class = 1 if prob > 0.5 else 0

        return predicted_class, prob
