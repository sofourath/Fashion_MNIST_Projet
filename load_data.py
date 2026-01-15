import mnist_reader
import pywt
import numpy as np

class DataLoader:
    def __init__(self, data_path='data', wavelet='bior1.3', train_samples=6000, test_samples=1000):
        self.data_path = data_path
        self.wavelet = wavelet
        self.train_samples = train_samples
        self.test_samples = test_samples
        self._load_and_preprocess()

    def _load_and_preprocess(self):
        # Charger les données
        train_images, train_labels = mnist_reader.load_mnist(self.data_path, kind='train')
        test_images, test_labels = mnist_reader.load_mnist(self.data_path, kind='t10k')

        # Extraire les caractéristiques
        self.X_train = self._extract_features(train_images)[:self.train_samples]
        self.y_train = train_labels[:self.train_samples]
        self.X_test = self._extract_features(test_images)[:self.test_samples]
        self.y_test = test_labels[:self.test_samples]

    def _extract_features(self, images):
        features = []
        for img in images:
            img_reshaped = img.reshape(28, 28)
            LL, (LH, HL, HH) = pywt.dwt2(img_reshaped, self.wavelet)
            feat = np.concatenate([LL.ravel(), LH.ravel(), HL.ravel(), HH.ravel()])
            features.append(feat)
        return np.array(features)
