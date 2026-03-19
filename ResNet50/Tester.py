import tensorflow as tf
import tensorflow_datasets as tfds
import os
import sys
import shutil
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
import tkinter as tk
from tkinter import filedialog, messagebox

# --- AYARLAR VE YOL TANIMLAMALARI ---
# Betiğin çalıştığı klasörü al
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Çalışma dizinini betiğin olduğu yere sabitle
os.chdir(SCRIPT_DIR)

print(f"--- ÇALIŞMA ORTAMI: {SCRIPT_DIR} ---")

# Klasör yolları
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
DATASET_ROOT = os.path.join(PARENT_DIR, "datasets")

print(f"--- DATASET KONUMU: {DATASET_ROOT} ---")

TFDS_DATA_DIR = os.path.join(DATASET_ROOT, "tfds_data") 
MODEL_PATH = os.path.join(SCRIPT_DIR, "best_model_resnet.keras")

# --- KULLANICI AYARLARI (ÖN İŞLEME MODU) ---
# Modellerin veri beklentileri farklıdır. Doğru modu seçin:
# "raw"          : (VARSAYILAN) 0-255 arası ham veri. EfficientNet ve 'Preprocessing' katmanı içeren modeller için.
# "normalize"    : 0-1 arası veri (/ 255.0). Basit Custom CNN modelleri için.
# "resnet_caffe" : ResNet50/VGG16 özel modu. Renkleri BGR yapar ve merkezler (Normalize etmez).

PREPROCESS_MODE = "raw" 

# Global değişken olarak varsayılan boyut
DETECTED_IMAGE_SIZE = (128, 128)

# --- YARDIMCI FONKSİYONLAR ---

def setup_kaggle_auth():
    """Kaggle.json dosyasını kontrol eder, yoksa kullanıcıdan ister."""
    kaggle_dir = os.path.expanduser("~/.kaggle")
    kaggle_json_path = os.path.join(kaggle_dir, "kaggle.json")

    if not os.path.exists(kaggle_json_path):
        print("\nUYARI: Kaggle API anahtarı (kaggle.json) sistemde bulunamadı.")
        print("Lütfen açılan pencereden 'kaggle.json' dosyasını seçin.")
        
        root = tk.Tk()
        root.withdraw()
        
        json_file = filedialog.askopenfilename(
            title="Lütfen kaggle.json dosyasını seçin",
            filetypes=[("JSON Dosyaları", "*.json"), ("Tüm Dosyalar", "*.*")]
        )
        
        if json_file and os.path.basename(json_file) == 'kaggle.json':
            try:
                os.makedirs(kaggle_dir, exist_ok=True)
                shutil.copy(json_file, kaggle_json_path)
                print(f"BAŞARILI: kaggle.json şuraya kopyalandı: {kaggle_json_path}")
                os.chmod(kaggle_json_path, 0o600)
            except Exception as e:
                messagebox.showerror("Hata", f"Dosya kopyalanırken hata oluştu:\n{e}")
                sys.exit(1)
        else:
            messagebox.showwarning("İptal", "kaggle.json seçilmedi. Veri setleri indirilemeyebilir.")
    else:
        print(f"Kaggle yetkilendirmesi mevcut: {kaggle_json_path}")

def download_dataset_if_missing(dataset_path, kaggle_slug):
    """Veri seti klasörü yoksa Kaggle Python API ile indirmeyi dener."""
    # Klasör var ama boşsa da indirmeyi deneyelim
    is_empty = True
    if os.path.exists(dataset_path):
        if os.listdir(dataset_path): # Klasör doluysa
            is_empty = False

    if not os.path.exists(dataset_path) or is_empty:
        print(f"\nUYARI: '{dataset_path}' bulunamadı veya boş.")
        print(f"İndiriliyor: {kaggle_slug}...")
        
        setup_kaggle_auth()

        try:
            # GÜNCELLEME: Subprocess yerine doğrudan Python API kullanıyoruz
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            
            # Klasörü oluştur
            os.makedirs(dataset_path, exist_ok=True)
            
            # İndirme işlemi
            api.dataset_download_files(kaggle_slug, path=dataset_path, unzip=True)
            print("İndirme başarılı.")
            
        except ImportError:
            print("\n!!! HATA: 'kaggle' kütüphanesi yüklü değil veya bulunamadı.")
            print("Lütfen 'pip install kaggle' komutunu çalıştırın.")
            sys.exit(1)
        except Exception as e:
            print(f"\n!!! HATA: Kaggle API ile indirme başarısız oldu: {e}")
            print("Lütfen internet bağlantınızı ve kaggle.json dosyanızı kontrol edin.")
            sys.exit(1)
    else:
        print(f"Kontrol edildi: {dataset_path} mevcut.")

def get_folder_names(path):
    """Bir klasördeki alt klasör isimlerini alfabetik sırayla döndürür."""
    if not os.path.exists(path):
        return []
    names = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))])
    if not names:
        print(f"UYARI: '{path}' konumunda hiç alt klasör (sınıf) bulunamadı!")
    return names

# --- ADIM 1: VERİ SETİ VE ETİKET KONTROLÜ ---
print("\n--- ADIM 1: Etiket Haritası (Label Map) Oluşturuluyor ---")

# 1.1: Oxford Flowers (TFDS)
print("1. Oxford Flowers etiketleri alınıyor (TFDS)...")
try:
    os.makedirs(TFDS_DATA_DIR, exist_ok=True)
    ds_flowers, ds_info = tfds.load(
        'oxford_flowers102',
        split='train',
        with_info=True,
        as_supervised=True,
        data_dir=TFDS_DATA_DIR
    )
    flower_labels = ds_info.features['label'].names
    NUM_CLASSES_FLOWERS = ds_info.features['label'].num_classes
    print(f"   -> {NUM_CLASSES_FLOWERS} Çiçek sınıfı bulundu.")
except Exception as e:
    print(f"HATA: TFDS Flowers yüklenirken hata oluştu: {e}")
    sys.exit(1)

# 1.2: Kelebekler
print("2. Kelebek etiketleri kontrol ediliyor...")
butterflies_path = os.path.join(DATASET_ROOT, "butterflies")
download_dataset_if_missing(butterflies_path, "gpiosenka/butterfly-images40-species")

butterflies_train_path = os.path.join(butterflies_path, "train")
butterfly_labels = get_folder_names(butterflies_train_path)
NUM_CLASSES_BUTTERFLIES = len(butterfly_labels)
print(f"   -> {NUM_CLASSES_BUTTERFLIES} Kelebek sınıfı bulundu.")

# 1.3: Kuşlar
print("3. Kuş etiketleri kontrol ediliyor...")
birds_path = os.path.join(DATASET_ROOT, "birds", "100-bird-species")
birds_download_path = os.path.join(DATASET_ROOT, "birds")

# Klasör kontrolü (path)
target_bird_train = None
if os.path.exists(os.path.join(birds_download_path, "train")):
    target_bird_train = os.path.join(birds_download_path, "train")
elif os.path.exists(os.path.join(birds_path, "train")):
    target_bird_train = os.path.join(birds_path, "train")

# Eğer train klasörü yoksa indir
if not target_bird_train:
     download_dataset_if_missing(birds_download_path, "filiprejmus/randomizedbackground100birdspecies")
     # İndirdikten sonra tekrar yolu belirle
     if os.path.exists(os.path.join(birds_download_path, "train")):
        target_bird_train = os.path.join(birds_download_path, "train")
     elif os.path.exists(os.path.join(birds_path, "train")):
        target_bird_train = os.path.join(birds_path, "train")
     else:
         # İndirme başarılı ama beklenen klasör yapısı farklı olabilir, bir seviye daha içe bakalım
         pass

# Son bir kontrol
if os.path.exists(os.path.join(birds_download_path, "train")):
    target_bird_train = os.path.join(birds_download_path, "train")
elif os.path.exists(os.path.join(birds_path, "train")):
    target_bird_train = os.path.join(birds_path, "train")

if target_bird_train:
    bird_labels = get_folder_names(target_bird_train)
else:
    bird_labels = []
    print("UYARI: Kuş veri seti 'train' klasörü bulunamadı!")

NUM_CLASSES_BIRDS = len(bird_labels)
print(f"   -> {NUM_CLASSES_BIRDS} Kuş sınıfı bulundu.")

# 1.4: Birleştirme
master_label_list = butterfly_labels + flower_labels + bird_labels
TOTAL_CLASSES = len(master_label_list)

print(f"\nBAŞARILI: Toplam {TOTAL_CLASSES} etiket oluşturuldu.")
print(f"(Sıra: Kelebek[{NUM_CLASSES_BUTTERFLIES}] + Çiçek[{NUM_CLASSES_FLOWERS}] + Kuş[{NUM_CLASSES_BIRDS}])")

# --- ADIM 2: MODELİ YÜKLE ---
print(f"\n--- ADIM 2: Model Yükleniyor: {MODEL_PATH} ---")

if not os.path.exists(MODEL_PATH):
    print(f"!!! HATA: '{MODEL_PATH}' dosyası bulunamadı.")
    sys.exit(1)

try:
    model = load_model(MODEL_PATH)
    print("Model başarıyla yüklendi.")

    # --- MODEL GİRİŞ BOYUTU ALGILAMA ---
    try:
        # model.input_shape genellikle (None, Height, Width, Channels) döner
        input_shape = model.input_shape
        
        # Eğer çoklu giriş varsa ilkini al
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
            
        # (None, H, W, 3) varsayımıyla 1. ve 2. indeksleri alıyoruz
        h, w = input_shape[1], input_shape[2]
        
        if h is not None and w is not None:
            DETECTED_IMAGE_SIZE = (h, w)
            print(f"-> Modelin beklediği giriş boyutu algılandı: {DETECTED_IMAGE_SIZE}")
        else:
            print(f"-> Model giriş boyutları belirsiz (None), varsayılan {DETECTED_IMAGE_SIZE} kullanılacak.")
            
    except Exception as size_error:
        print(f"-> Giriş boyutu algılanırken uyarı: {size_error}")
        print(f"-> Varsayılan boyut {DETECTED_IMAGE_SIZE} kullanılacak.")
    
    # --- KRİTİK KONTROL ---
    model_output_shape = model.output_shape
    if isinstance(model_output_shape, list):
        expected_classes = model_output_shape[0][-1]
    else:
        expected_classes = model_output_shape[-1]
        
    print(f"Model Beklentisi: {expected_classes} sınıf.")
    print(f"Bulunan Etiketler: {TOTAL_CLASSES} sınıf.")
    
    if expected_classes != TOTAL_CLASSES:
        print("\n" + "!"*50)
        print("!!! DİKKAT: SINIF SAYISI UYUŞMAZLIĞI !!!")
        print(f"Model {expected_classes} sınıf bekliyor, ancak {TOTAL_CLASSES} sınıf bulundu.")
        print("Veri setleri eksik indiği için 'Index Error' alabilirsiniz.")
        print("!"*50 + "\n")
        
except Exception as e:
    print(f"Model yüklenirken kritik hata: {e}")
    sys.exit(1)

# --- ADIM 3: RESİM SEÇ VE TAHMİN ET ---
def predict_image():
    global DETECTED_IMAGE_SIZE
    print("\n--- ADIM 3: Resim Seçimi ---")
    
    root = tk.Tk()
    root.withdraw()
    
    print("Lütfen açılan pencereden test edilecek resmi seçin...")
    file_path = filedialog.askopenfilename(
        title="Test Edilecek Resmi Seçin",
        filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.webp *.bmp")]
    )
    
    if not file_path:
        print("Dosya seçilmedi. Çıkış yapılıyor.")
        return

    try:
        # Görüntü İşleme
        print(f"Resim işleniyor (Hedef Boyut: {DETECTED_IMAGE_SIZE})...")
        img = Image.open(file_path).convert('RGB')
        
        plt.figure(figsize=(6, 6))
        plt.imshow(img)
        plt.title(f"Seçilen: {os.path.basename(file_path)}")
        plt.axis("off")
        
        # Model için hazırlık - ALGILANAN BOYUTU KULLAN
        img_resized = img.resize(DETECTED_IMAGE_SIZE)
        img_array = np.array(img_resized)
        
        # --- ÖN İŞLEME MANTIĞI (GÜNCELLENDİ) ---
        if PREPROCESS_MODE == "raw":
            print("Ön İşleme: RAW (0-255). (EfficientNet / Dahili Katmanlı Modeller)")
            # İşlem yok, img_array 0-255 kalır.
            
        elif PREPROCESS_MODE == "normalize":
            print("Ön İşleme: NORMALIZE (0-1). (/ 255.0 işlemi)")
            img_array = img_array / 255.0
            
        elif PREPROCESS_MODE == "resnet_caffe":
            print("Ön İşleme: RESNET CAFFE. (tf.keras.applications.resnet50.preprocess_input)")
            # Dikkat: Bu fonksiyon genellikle float32 ve kopya array ister
            img_array = img_array.astype('float32')
            img_array = resnet_preprocess(img_array)
            
        else:
            print(f"UYARI: Bilinmeyen mod '{PREPROCESS_MODE}'. Varsayılan RAW kullanılıyor.")
        
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Tahmin
        predictions = model.predict(img_batch)
        predicted_index = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100
        
        # GÜVENLİK KONTROLÜ
        if predicted_index >= len(master_label_list):
            print(f"\n!!! HATA: Model {predicted_index} indeksini tahmin etti ama liste {len(master_label_list)} elemanlı.")
            print("Eksik veri seti var (Muhtemelen Kuşlar).")
            
            plt.title(f"Bilinmeyen Sınıf (Index: {predicted_index})")
            plt.show()
            return

        predicted_label = master_label_list[predicted_index]
        
        print("\n" + "="*30)
        print(f" TAHMİN SONUCU")
        print("="*30)
        print(f"Dosya: {os.path.basename(file_path)}")
        print(f"Tahmin: {predicted_label}")
        print(f"Güven: %{confidence:.2f}")
        
        # Yorumlama
        KELEBEK_BITIS = NUM_CLASSES_BUTTERFLIES
        CICEK_BITIS = NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS

        result_text = ""
        category = "BİLİNMEYEN"
        if predicted_index >= CICEK_BITIS:
            category = "KUŞ"
            if "albatross" in predicted_label.lower():
                result_text = "MÜKEMMEL! Model 'Albatros' olduğunu bildi."
            else:
                result_text = "Başarılı. Model bir Kuş türü tahmin etti."
        elif predicted_index >= KELEBEK_BITIS:
            category = "ÇİÇEK"
            result_text = "Model bunu bir Çiçek olarak sınıflandırdı."
        else:
            category = "KELEBEK"
            result_text = "Model bunu bir Kelebek olarak sınıflandırdı."
            
        print(f"Kategori: {category}")
        print(f"Yorum: {result_text}")
        print("="*30)

        plt.title(f"Tahmin: {predicted_label} (%{confidence:.1f}) - {category}")
        plt.show()

    except Exception as e:
        print(f"HATA: Resim işlenirken sorun oluştu: {e}")
        import traceback
        traceback.print_exc()

# --- DÖNGÜ ---
if __name__ == "__main__":
    while True:
        predict_image()
        secim = input("\nBaşka bir resim test etmek ister misiniz? (e/h): ").lower()
        if secim != 'e':
            print("Program kapatılıyor. İyi günler!")
            break