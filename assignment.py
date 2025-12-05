"""
Diferansiyel Denklemler Ödev 1
Öğrenci: Semih Mert UTKAN 20011089
Konu: Regresyon ve Optimizasyon ile Soru-Cevap Kalite Puanlaması

Bu program şunları gerçekleştirir:
- Kısım A: GD, SGD ve Adam optimizerleri ile regresyon modeli
- Kısım B: T-SNE ile optimizasyon yörüngesinin görselleştirilmesi
- Bonus 1: Eğitim kümesi büyüklüğünün performansa etkisi
- Bonus 2: Ek optimizer'lar (RMSprop, AdaGrad)
- Bonus 3: 2 katmanlı MLP modeli
"""

# Gerekli kütüphaneleri içe aktarma
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.manifold import TSNE
import os

# Sonuç klasörlerini oluşturma
os.makedirs('results/plots', exist_ok=True)
os.makedirs('results/bonus', exist_ok=True)


# ============================================================================
# KISIM A: REGRESYON MODELİ
# ============================================================================

class RegressionModel:
    """
    Basit regresyon modeli: çıkış = tanh(w * x)
    Giriş: birleştirilmiş soru ve cevap gömüleri (2d boyutlu)
    Çıkış: +1 (iyi cevap) veya -1 (kötü cevap)
    """

    def __init__(self, input_dim):
        """
        Model parametrelerini başlatma
        input_dim: Giriş özelliklerinin boyutu (2d: soru gömülü + cevap gömülü)
        """
        self.input_dim = input_dim  # 2d boyutlu (soru + cevap gömüleri)
        self.w = None  # Öğrenilecek parametreler (bias dahil 2d+1 boyutlu)

    def initialize_weights(self, seed=None):
        """
        Ağırlıkları rastgele başlatma (Xavier initialization kullanarak)
        seed: Rastgele sayı üreteci için tohum değeri
        """
        if seed is not None:
            np.random.seed(seed)
        # Xavier initialization: ağırlıklar küçük rastgele değerlerle başlatılır
        self.w = np.random.randn(self.input_dim + 1) * np.sqrt(2.0 / self.input_dim)

    def forward(self, X):
        """
        İleri yayılım: çıkış = tanh(w * x)
        X: (n_samples, input_dim) boyutunda giriş verisi
        Döndürür: (n_samples,) boyutunda tahminler
        """
        # Bias terimi ekleme: Her örneğin sonuna 1 ekle
        X_bias = np.column_stack([X, np.ones(X.shape[0])])
        # Model çıkışını hesaplama: tanh(w^T * x)
        return np.tanh(X_bias @ self.w)

    def compute_loss(self, X, y):
        """
        Ortalama kare hata (MSE) kaybını hesaplama
        """
        predictions = self.forward(X)
        # MSE = ortalama((tahmin - gerçek)^2)
        return np.mean((predictions - y) ** 2)

    def compute_accuracy(self, X, y):
        """
        Sınıflandırma doğruluğunu hesaplama
        """
        predictions = self.forward(X)
        # Tahminleri -1 veya +1'e yuvarlama (işaret fonksiyonu ile)
        predicted_labels = np.sign(predictions)
        # Doğru tahmin oranını hesaplama
        return np.mean(predicted_labels == y)

    def compute_gradient(self, X, y):
        """
        Gradyan hesaplama (türev alma)
        Formül: d_loss/d_w = (2/n) * X^T * (tahmin - y) * (1 - tanh^2(z))
        """
        # Bias terimi ekleme
        X_bias = np.column_stack([X, np.ones(X.shape[0])])
        # Ağırlıklı toplamı hesaplama
        z = X_bias @ self.w
        # Tanh aktivasyonunu uygulama
        predictions = np.tanh(z)
        # Hatayı hesaplama
        error = predictions - y
        # Tanh'ın türevini hesaplama: d(tanh(z))/dz = 1 - tanh^2(z)
        dtanh = 1 - predictions ** 2
        # Gradyanı hesaplama (geri yayılım)
        gradient = (2.0 / X.shape[0]) * X_bias.T @ (error * dtanh)
        return gradient


# ============================================================================
# OPTİMİZERLER (Optimizasyon Algoritmaları)
# ============================================================================

class GradientDescent:
    """
    Gradyan İniş (Gradient Descent - GD) optimizer'ı
    En basit optimizasyon algoritması
    """

    def __init__(self, learning_rate=0.01):
        """
        learning_rate: Öğrenme oranı (adım büyüklüğü)
        """
        self.learning_rate = learning_rate
        self.name = "GD"

    def step(self, model, gradient):
        """
        Parametre güncelleme adımı
        Güncelleme kuralı: w = w - lr * gradyan
        """
        model.w -= self.learning_rate * gradient

    def reset(self):
        """Optimizer durumunu sıfırlama (GD için gerekli değil)"""
        pass


class SGD:
    """
    Stokastik Gradyan İniş (Stochastic Gradient Descent - SGD) optimizer'ı
    Her adımda sadece bir mini-batch kullanarak güncelleme yapar
    """

    def __init__(self, learning_rate=0.01):
        """
        learning_rate: Öğrenme oranı
        """
        self.learning_rate = learning_rate
        self.name = "SGD"

    def step(self, model, gradient):
        """
        Parametre güncelleme adımı
        """
        model.w -= self.learning_rate * gradient

    def reset(self):
        """Optimizer durumunu sıfırlama"""
        pass


class Adam:
    """
    Adam (Adaptive Moment Estimation) optimizer'ı
    Adaptif öğrenme oranları kullanır - her parametre için farklı oran
    """

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """
        learning_rate: Öğrenme oranı
        beta1: Birinci moment (momentum) için üstel azalma oranı
        beta2: İkinci moment (varyans) için üstel azalma oranı
        epsilon: Sıfıra bölmeyi önlemek için küçük sayı
        """
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.name = "Adam"
        self.reset()

    def reset(self):
        """Optimizer durumunu sıfırlama"""
        self.m = None  # Birinci moment (gradyan ortalaması)
        self.v = None  # İkinci moment (gradyan karesinin ortalaması)
        self.t = 0     # Zaman adımı sayacı

    def step(self, model, gradient):
        """
        Adam güncelleme adımı (bias düzeltmesi ile)
        """
        # İlk çağrıda moment vektörlerini başlatma
        if self.m is None:
            self.m = np.zeros_like(gradient)
            self.v = np.zeros_like(gradient)

        # Zaman adımını artırma
        self.t += 1

        # Birinci momenti güncelleme (momentum)
        self.m = self.beta1 * self.m + (1 - self.beta1) * gradient
        # İkinci momenti güncelleme (varyans)
        self.v = self.beta2 * self.v + (1 - self.beta2) * (gradient ** 2)

        # Bias düzeltmesi (başlangıçtaki sıfır başlatmanın etkisini giderme)
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)

        # Parametreleri güncelleme
        model.w -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


# BONUS: Ek Optimizer'lar
class RMSprop:
    """
    RMSprop (Root Mean Square Propagation) optimizer'ı
    Her parametre için adaptif öğrenme oranı kullanır
    """

    def __init__(self, learning_rate=0.001, decay_rate=0.9, epsilon=1e-8):
        """
        learning_rate: Öğrenme oranı
        decay_rate: Geçmiş gradyanların ağırlığı için azalma oranı
        epsilon: Sıfıra bölmeyi önlemek için küçük sayı
        """
        self.learning_rate = learning_rate
        self.decay_rate = decay_rate
        self.epsilon = epsilon
        self.name = "RMSprop"
        self.reset()

    def reset(self):
        """Optimizer durumunu sıfırlama"""
        self.v = None  # Gradyan karelerinin hareketli ortalaması

    def step(self, model, gradient):
        """RMSprop güncelleme adımı"""
        if self.v is None:
            self.v = np.zeros_like(gradient)

        # Gradyan karelerinin hareketli ortalamasını güncelleme
        self.v = self.decay_rate * self.v + (1 - self.decay_rate) * (gradient ** 2)
        # Parametreleri güncelleme (adaptif öğrenme oranı ile)
        model.w -= self.learning_rate * gradient / (np.sqrt(self.v) + self.epsilon)


class AdaGrad:
    """
    AdaGrad (Adaptive Gradient) optimizer'ı
    Geçmişteki tüm gradyanları birikimli olarak kullanır
    """

    def __init__(self, learning_rate=0.01, epsilon=1e-8):
        """
        learning_rate: Öğrenme oranı
        epsilon: Sıfıra bölmeyi önlemek için küçük sayı
        """
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.name = "AdaGrad"
        self.reset()

    def reset(self):
        """Optimizer durumunu sıfırlama"""
        self.G = None  # Gradyan karelerinin birikimli toplamı

    def step(self, model, gradient):
        """AdaGrad güncelleme adımı"""
        if self.G is None:
            self.G = np.zeros_like(gradient)

        # Gradyan karelerini birikimli olarak toplama
        self.G += gradient ** 2
        # Parametreleri güncelleme (birikimli gradyana göre azalan öğrenme oranı)
        model.w -= self.learning_rate * gradient / (np.sqrt(self.G) + self.epsilon)


# ============================================================================
# EĞİTİM FONKSİYONU
# ============================================================================

def train_model(model, optimizer, X_train, y_train, X_test, y_test,
                n_epochs=100, batch_size=None, record_trajectory=False, verbose=True):
    """
    Regresyon modelini eğitme

    Parametreler:
        model: RegressionModel nesnesi
        optimizer: Optimizer nesnesi (GD, SGD, Adam, vb.)
        X_train, y_train: Eğitim verisi
        X_test, y_test: Test verisi
        n_epochs: Epoch sayısı (tüm veri üzerinden kaç kez geçileceği)
        batch_size: Mini-batch boyutu (None = tüm veri)
        record_trajectory: Kısım B için ağırlık yörüngesini kaydet
        verbose: Eğitim sürecini ekrana yazdır

    Döndürür:
        history: Eğitim metrikleri ve yörüngelerini içeren sözlük
    """
    # Eğitim sürecinde kaydedilecek metrikler için sözlük
    history = {
        'train_loss': [],    # Eğitim kaybı
        'test_loss': [],     # Test kaybı
        'train_acc': [],     # Eğitim doğruluğu
        'test_acc': [],      # Test doğruluğu
        'time': [],          # Geçen süre
        'updates': [],       # Güncelleme sayısı
        'weights': [] if record_trajectory else None  # Ağırlık yörüngesi (Kısım B için)
    }

    # Eğitim ayarları
    n_samples = X_train.shape[0]
    batch_size = batch_size if batch_size else n_samples
    n_batches = max(1, n_samples // batch_size)
    update_count = 0
    start_time = time.time()

    # Epoch döngüsü (her epoch tüm veri üzerinden bir geçiş)
    for epoch in range(n_epochs):
        # Eğitim verisini karıştırma (her epoch'ta farklı sıralama)
        indices = np.random.permutation(n_samples)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        # Mini-batch eğitimi
        for batch_idx in range(n_batches):
            # Batch'i belirleme
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, n_samples)
            X_batch = X_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx]

            # Gradyanı hesaplama ve parametreleri güncelleme
            gradient = model.compute_gradient(X_batch, y_batch)
            optimizer.step(model, gradient)
            update_count += 1

        # Her epoch sonunda metrikleri kaydetme
        history['train_loss'].append(model.compute_loss(X_train, y_train))
        history['test_loss'].append(model.compute_loss(X_test, y_test))
        history['train_acc'].append(model.compute_accuracy(X_train, y_train))
        history['test_acc'].append(model.compute_accuracy(X_test, y_test))
        history['time'].append(time.time() - start_time)
        history['updates'].append(update_count)

        # Kısım B için: Ağırlık yörüngesini kaydetme
        if record_trajectory:
            history['weights'].append(model.w.copy())

        # İlerlemeyi ekrana yazdırma
        if verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
            print(f"Epoch {epoch+1}/{n_epochs} - "
                  f"Train Acc: {history['train_acc'][-1]:.4f}, "
                  f"Test Acc: {history['test_acc'][-1]:.4f}")

    return history


# ============================================================================
# KISIM A: GÖRSELLEŞTİRME FONKSİYONLARI
# ============================================================================

def plot_training_curves(results, optimizer_name):
    """
    Eğitim eğrilerini çizme: Süre/Epoch vs Kayıp/Doğruluk

    Parametreler:
        results: Farklı başlangıç ağırlıkları için sonuçlar sözlüğü
        optimizer_name: Optimizer adı (GD, SGD, Adam)
    """
    # 2x2 boyutunda grafik oluşturma (4 alt grafik)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Grafik 1: Süre vs Kayıp
    ax = axes[0, 0]
    for seed, history in results.items():
        # Her başlangıç ağırlığı için eğitim ve test kayıplarını çizme
        ax.plot(history['time'], history['train_loss'], label=f'Train (seed {seed})', alpha=0.7)
        ax.plot(history['time'], history['test_loss'], label=f'Test (seed {seed})', alpha=0.7, linestyle='--')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Loss')
    ax.set_title(f'{optimizer_name}: Time vs Loss')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Grafik 2: Epoch vs Kayıp
    ax = axes[0, 1]
    for seed, history in results.items():
        epochs = range(len(history['train_loss']))
        ax.plot(epochs, history['train_loss'], label=f'Train (seed {seed})', alpha=0.7)
        ax.plot(epochs, history['test_loss'], label=f'Test (seed {seed})', alpha=0.7, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(f'{optimizer_name}: Epoch vs Loss')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Grafik 3: Süre vs Doğruluk
    ax = axes[1, 0]
    for seed, history in results.items():
        ax.plot(history['time'], history['train_acc'], label=f'Train (seed {seed})', alpha=0.7)
        ax.plot(history['time'], history['test_acc'], label=f'Test (seed {seed})', alpha=0.7, linestyle='--')
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{optimizer_name}: Time vs Accuracy')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Grafik 4: Epoch vs Doğruluk
    ax = axes[1, 1]
    for seed, history in results.items():
        epochs = range(len(history['train_acc']))
        ax.plot(epochs, history['train_acc'], label=f'Train (seed {seed})', alpha=0.7)
        ax.plot(epochs, history['test_acc'], label=f'Test (seed {seed})', alpha=0.7, linestyle='--')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{optimizer_name}: Epoch vs Accuracy')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Grafikleri kaydetme
    plt.tight_layout()
    plt.savefig(f'results/plots/{optimizer_name}_training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# KISIM B: T-SNE GÖRSELLEŞTİRME
# ============================================================================

def visualize_trajectories(results, optimizer_name):
    """
    Optimizasyon yörüngelerini T-SNE ile 2 boyutta görselleştirme

    Parametreler:
        results: Farklı başlangıç ağırlıkları için sonuçlar sözlüğü
        optimizer_name: Optimizer adı
    """
    print(f"  Creating T-SNE visualization for {optimizer_name}...")

    # Tüm ağırlık yörüngelerini toplama
    all_weights = []
    for seed, history in results.items():
        if history['weights']:
            all_weights.extend(history['weights'])

    # Eğer kayıtlı ağırlık yoksa çıkış yap
    if not all_weights:
        return

    # Listeyi numpy dizisine çevirme
    all_weights = np.array(all_weights)

    # T-SNE uygulama: Yüksek boyutlu ağırlıkları 2 boyuta indirgeme
    # T-SNE: Benzer ağırlıkları 2D uzayda yakın noktalara dönüştürür
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_weights)-1))
    weights_2d = tsne.fit_transform(all_weights)

    # Yörüngeleri çizme
    plt.figure(figsize=(12, 10))
    colors = ['blue', 'red', 'green', 'orange', 'purple']

    # Her başlangıç ağırlığı için yörüngeyi çizme
    idx = 0
    for i, (seed, history) in enumerate(results.items()):
        if history['weights']:
            n_points = len(history['weights'])
            trajectory = weights_2d[idx:idx + n_points]

            # Yörünge çizgisini çizme
            plt.plot(trajectory[:, 0], trajectory[:, 1],
                    color=colors[i], alpha=0.6, linewidth=2, label=f'Seed {seed}')

            # Başlangıç noktasını işaretleme (daire)
            plt.scatter(trajectory[0, 0], trajectory[0, 1],
                       color=colors[i], marker='o', s=200, edgecolors='black', linewidths=2)

            # Bitiş noktasını işaretleme (yıldız)
            plt.scatter(trajectory[-1, 0], trajectory[-1, 1],
                       color=colors[i], marker='*', s=300, edgecolors='black', linewidths=2)

            idx += n_points

    plt.xlabel('T-SNE Dimension 1', fontsize=12)
    plt.ylabel('T-SNE Dimension 2', fontsize=12)
    plt.title(f'{optimizer_name}: Optimization Trajectories (5 different initial weights)', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/plots/{optimizer_name}_trajectory.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# BONUS 1: EĞİTİM KÜMESİ BÜYÜKLÜĞÜNÜN ETKİSİ
# ============================================================================

def analyze_training_size_effect(X_train, y_train, X_test, y_test, input_dim):
    """
    Eğitim kümesi büyüklüğünün model performansına etkisini analiz etme

    Parametreler:
        X_train, y_train: Eğitim verisi
        X_test, y_test: Test verisi
        input_dim: Giriş boyutu
    """
    print("\n" + "="*80)
    print("BONUS 1: TRAINING SET SIZE EFFECT")
    print("="*80)

    # Test edilecek eğitim kümesi büyüklükleri
    train_sizes = [20, 40, 60, 80, 100]
    n_runs = 3  # Her büyüklük için kaç kez çalıştırılacak (istatistiksel güvenilirlik için)

    # Sonuçları saklamak için sözlük
    results = {'sizes': train_sizes, 'test_acc_mean': [], 'test_acc_std': []}

    # Her eğitim kümesi büyüklüğü için
    for size in train_sizes:
        print(f"\nTraining with {size} samples...")
        test_accs = []

        # Birkaç kez çalıştırarak ortalama alma
        for run in range(n_runs):
            # Eğitim verisinden rastgele alt küme seçme
            indices = np.random.choice(len(X_train), size=size, replace=False)
            X_subset = X_train[indices]
            y_subset = y_train[indices]

            # Model oluşturma ve eğitme
            model = RegressionModel(input_dim)
            model.initialize_weights(seed=42 + run)
            optimizer = Adam(learning_rate=0.001)

            history = train_model(model, optimizer, X_subset, y_subset, X_test, y_test,
                                n_epochs=100, verbose=False)
            test_accs.append(history['test_acc'][-1])

        # Ortalama ve standart sapmayı kaydetme
        results['test_acc_mean'].append(np.mean(test_accs))
        results['test_acc_std'].append(np.std(test_accs))
        print(f"  Test Accuracy: {np.mean(test_accs):.4f} ± {np.std(test_accs):.4f}")

    # Sonuçları görselleştirme
    plt.figure(figsize=(10, 6))
    plt.errorbar(results['sizes'], results['test_acc_mean'], yerr=results['test_acc_std'],
                marker='o', capsize=5, linewidth=2, markersize=8)
    plt.xlabel('Training Set Size', fontsize=12)
    plt.ylabel('Test Accuracy', fontsize=12)
    plt.title('Effect of Training Set Size on Model Performance', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/bonus/training_size_effect.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\nPlot saved: results/bonus/training_size_effect.png")


# ============================================================================
# BONUS 3: 2 KATMANLI MLP (Çok Katmanlı Algılayıcı)
# ============================================================================

class MLPModel:
    """
    2 katmanlı Çok Katmanlı Algılayıcı (Multi-Layer Perceptron)
    Giriş -> Gizli Katman (64 nöron) -> Çıkış
    """

    def __init__(self, input_dim, hidden_dim=64):
        """
        input_dim: Giriş boyutu
        hidden_dim: Gizli katman nöron sayısı
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.w1 = None  # Giriş -> Gizli katman ağırlıkları
        self.b1 = None  # Gizli katman bias'ı
        self.w2 = None  # Gizli katman -> Çıkış ağırlıkları
        self.b2 = None  # Çıkış katmanı bias'ı

    def initialize_weights(self, seed=None):
        """Ağırlıkları Xavier initialization ile başlatma"""
        if seed is not None:
            np.random.seed(seed)
        # Birinci katman ağırlıkları
        self.w1 = np.random.randn(self.input_dim, self.hidden_dim) * np.sqrt(2.0 / self.input_dim)
        self.b1 = np.zeros(self.hidden_dim)
        # İkinci katman ağırlıkları
        self.w2 = np.random.randn(self.hidden_dim, 1) * np.sqrt(2.0 / self.hidden_dim)
        self.b2 = np.zeros(1)

    def forward(self, X):
        """
        İleri yayılım: İki katmandan geçirme
        Giriş -> tanh(w1*x + b1) -> tanh(w2*h + b2) -> Çıkış
        """
        self.X = X
        # Gizli katman hesaplama
        self.z1 = X @ self.w1 + self.b1  # Ağırlıklı toplam
        self.a1 = np.tanh(self.z1)        # Aktivasyon (tanh)
        # Çıkış katmanı hesaplama
        self.z2 = self.a1 @ self.w2 + self.b2  # Ağırlıklı toplam
        self.a2 = np.tanh(self.z2)              # Aktivasyon (tanh)
        return self.a2.flatten()

    def compute_loss(self, X, y):
        """Kayıp hesaplama (MSE)"""
        predictions = self.forward(X)
        return np.mean((predictions - y) ** 2)

    def compute_accuracy(self, X, y):
        """Doğruluk hesaplama"""
        predictions = self.forward(X)
        predicted_labels = np.sign(predictions)
        return np.mean(predicted_labels == y)

    def compute_gradient(self, X, y):
        """
        Geri yayılım (Backpropagation) ile gradyan hesaplama
        Çıkıştan girişe doğru türevleri hesapla
        """
        n = X.shape[0]
        predictions = self.forward(X)

        # Çıkış katmanı gradyanları
        dz2 = (predictions - y).reshape(-1, 1) * (1 - self.a2 ** 2)  # Hata * tanh türevi
        dw2 = (2.0 / n) * self.a1.T @ dz2  # w2'nin gradyanı
        db2 = (2.0 / n) * np.sum(dz2, axis=0)  # b2'nin gradyanı

        # Gizli katman gradyanları (zincir kuralı ile)
        da1 = dz2 @ self.w2.T  # Gizli katmana gelen hata
        dz1 = da1 * (1 - self.a1 ** 2)  # Hata * tanh türevi
        dw1 = (2.0 / n) * X.T @ dz1  # w1'in gradyanı
        db1 = (2.0 / n) * np.sum(dz1, axis=0)  # b1'in gradyanı

        return {'w1': dw1, 'b1': db1, 'w2': dw2, 'b2': db2}


class MLPAdam:
    """MLP için Adam optimizer'ı (birden fazla parametre için)"""

    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.name = "Adam-MLP"
        self.reset()

    def reset(self):
        """Optimizer durumunu sıfırlama"""
        self.m = {}  # Her parametre için birinci moment
        self.v = {}  # Her parametre için ikinci moment
        self.t = 0   # Zaman adımı

    def step(self, model, gradients):
        """
        Tüm parametreleri güncelleme (w1, b1, w2, b2)
        """
        self.t += 1

        # Her parametre için Adam güncellemesi
        for param_name in ['w1', 'b1', 'w2', 'b2']:
            grad = gradients[param_name]

            # İlk çağrıda moment vektörlerini başlatma
            if param_name not in self.m:
                self.m[param_name] = np.zeros_like(grad)
                self.v[param_name] = np.zeros_like(grad)

            # Momentleri güncelleme
            self.m[param_name] = self.beta1 * self.m[param_name] + (1 - self.beta1) * grad
            self.v[param_name] = self.beta2 * self.v[param_name] + (1 - self.beta2) * (grad ** 2)

            # Bias düzeltmesi
            m_hat = self.m[param_name] / (1 - self.beta1 ** self.t)
            v_hat = self.v[param_name] / (1 - self.beta2 ** self.t)

            # Model parametrelerini güncelleme
            if param_name == 'w1':
                model.w1 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            elif param_name == 'b1':
                model.b1 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            elif param_name == 'w2':
                model.w2 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            elif param_name == 'b2':
                model.b2 -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


def train_mlp(X_train, y_train, X_test, y_test, input_dim):
    """2 katmanlı MLP modelini eğitme"""

    print("\n" + "="*80)
    print("BONUS 3: 2-LAYER MLP MODEL")
    print("="*80)

    # MLP modeli oluşturma
    model = MLPModel(input_dim, hidden_dim=64)
    model.initialize_weights(seed=42)
    optimizer = MLPAdam(learning_rate=0.001)

    # Eğitim metrikleri için sözlük
    history = {'train_acc': [], 'test_acc': [], 'train_loss': [], 'test_loss': []}

    # Eğitim döngüsü
    n_epochs = 100
    for epoch in range(n_epochs):
        # Gradyan hesaplama
        gradient = model.compute_gradient(X_train, y_train)
        # Parametreleri güncelleme
        optimizer.step(model, gradient)

        # Metrikleri kaydetme
        history['train_loss'].append(model.compute_loss(X_train, y_train))
        history['test_loss'].append(model.compute_loss(X_test, y_test))
        history['train_acc'].append(model.compute_accuracy(X_train, y_train))
        history['test_acc'].append(model.compute_accuracy(X_test, y_test))

        # İlerlemeyi yazdırma
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{n_epochs} - "
                  f"Train Acc: {history['train_acc'][-1]:.4f}, "
                  f"Test Acc: {history['test_acc'][-1]:.4f}")

    # MLP sonuçlarını görselleştirme
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    epochs = range(len(history['train_acc']))

    # Kayıp grafiği
    axes[0].plot(epochs, history['train_loss'], label='Train Loss')
    axes[0].plot(epochs, history['test_loss'], label='Test Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('MLP: Training Progress')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Doğruluk grafiği
    axes[1].plot(epochs, history['train_acc'], label='Train Accuracy')
    axes[1].plot(epochs, history['test_acc'], label='Test Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('MLP: Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/bonus/mlp_results.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nFinal MLP Test Accuracy: {history['test_acc'][-1]:.4f}")
    print("Plot saved: results/bonus/mlp_results.png")


# ============================================================================
# ANA FONKSİYON
# ============================================================================

def main():
    """
    Ana program: Tüm kısımları ve bonusları çalıştırır
    """
    print("="*80)
    print("DIFFERENTIAL EQUATIONS ASSIGNMENT 1")
    print("Question-Answer Quality Scoring with Optimization")
    print("="*80)

    # Veri kümelerini yükleme
    print("\nLoading datasets...")
    X_train = np.load('datas/X_train.npy')
    X_test = np.load('datas/X_test.npy')
    y_train = np.load('datas/y_train.npy')
    y_test = np.load('datas/y_test.npy')

    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    input_dim = X_train.shape[1]

    # Kısım A için optimizer'ları tanımlama
    optimizers = [
        ('GD', GradientDescent(learning_rate=0.01), None),  # Tam batch
        ('SGD', SGD(learning_rate=0.01), 10),  # Mini-batch boyutu 10
        ('Adam', Adam(learning_rate=0.001), None)  # Tam batch
    ]

    # 5 farklı başlangıç ağırlığı (seed değerleri)
    seeds = [42, 123, 456, 789, 1000]
    n_epochs = 100  # Epoch sayısı

    # ========================================================================
    # KISIM A & B: Her optimizer ile eğitim
    # ========================================================================

    for opt_name, optimizer, batch_size in optimizers:
        print("\n" + "="*80)
        print(f"TRAINING WITH {opt_name}")
        print("="*80)

        results = {}

        # Her başlangıç ağırlığı için eğitim
        for seed in seeds:
            print(f"\n--- Seed {seed} ---")

            # Model oluşturma ve başlatma
            model = RegressionModel(input_dim)
            model.initialize_weights(seed=seed)

            # Optimizer'ı sıfırlama (Adam için önemli)
            optimizer.reset()

            # Modeli eğitme (Kısım B için yörüngeleri kaydet)
            history = train_model(model, optimizer, X_train, y_train, X_test, y_test,
                                n_epochs=n_epochs, batch_size=batch_size,
                                record_trajectory=True)
            results[seed] = history
            print(f"Final Test Accuracy: {history['test_acc'][-1]:.4f}")

        # Kısım A: Eğitim eğrilerini çizme
        print(f"\nGenerating Part A plots for {opt_name}...")
        plot_training_curves(results, opt_name)

        # Kısım B: Yörüngeleri görselleştirme
        print(f"Generating Part B visualization for {opt_name}...")
        visualize_trajectories(results, opt_name)

    # ========================================================================
    # BONUS 2: Ek Optimizer'lar
    # ========================================================================

    print("\n" + "="*80)
    print("BONUS 2: ADDITIONAL OPTIMIZERS (RMSprop, AdaGrad)")
    print("="*80)

    bonus_optimizers = [
        ('RMSprop', RMSprop(learning_rate=0.001), None),
        ('AdaGrad', AdaGrad(learning_rate=0.01), None)
    ]

    for opt_name, optimizer, batch_size in bonus_optimizers:
        print(f"\n--- Training with {opt_name} ---")
        results = {}

        for seed in seeds:
            model = RegressionModel(input_dim)
            model.initialize_weights(seed=seed)
            optimizer.reset()

            history = train_model(model, optimizer, X_train, y_train, X_test, y_test,
                                n_epochs=n_epochs, batch_size=batch_size,
                                record_trajectory=True, verbose=False)
            results[seed] = history

        # Grafikleri oluşturma
        plot_training_curves(results, opt_name)
        visualize_trajectories(results, opt_name)

        # Ortalama doğruluğu yazdırma
        avg_test_acc = np.mean([h['test_acc'][-1] for h in results.values()])
        print(f"Average Test Accuracy: {avg_test_acc:.4f}")

    # ========================================================================
    # BONUS 1: Eğitim kümesi büyüklüğünün etkisi
    # ========================================================================

    analyze_training_size_effect(X_train, y_train, X_test, y_test, input_dim)

    # ========================================================================
    # BONUS 3: 2 katmanlı MLP
    # ========================================================================

    train_mlp(X_train, y_train, X_test, y_test, input_dim)

    # Tamamlandı mesajı
    print("\n" + "="*80)
    print("ASSIGNMENT COMPLETE!")
    print("="*80)
    print("\nAll results saved to 'results/' directory:")
    print("  - results/plots/: Training curves and trajectories")
    print("  - results/bonus/: Bonus analysis results")


# Programı çalıştırma
if __name__ == "__main__":
    main()
