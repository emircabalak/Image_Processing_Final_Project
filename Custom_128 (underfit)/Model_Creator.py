# --- ADIM 0: KÜTÜPHANELER VE BAĞLANTILAR ---

print("Adım 0: Kütüphaneler yükleniyor...")
import tensorflow as tf
import tensorflow_datasets as tfds
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from google.colab import drive, files
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import time

print("Adım 0: Google Drive'a bağlanılıyor (force_remount=True)...")
try:
    drive.mount('/content/drive', force_remount=True)
    print("Google Drive başarıyla bağlandı.")
except Exception as e:
    print(f"HATA: Drive bağlanamadı: {e}")
    raise e

# --- ADIM 1: KAGGLE API VE VERİ İNDİRME KONTROLÜ ---
print("\nAdım 1: Kaggle API (kaggle.json) kontrol ediliyor...")
KAGGLE_JSON_PATH = '/root/.kaggle/kaggle.json'
if not os.path.exists(KAGGLE_JSON_PATH):
    print("Kaggle API anahtarı bulunamadı. Lütfen 'kaggle.json' dosyanızı seçin.")
    uploaded = files.upload()
    if 'kaggle.json' not in uploaded:
        raise Exception("'kaggle.json' yüklenmedi. Hücreyi yeniden çalıştırın.")
    !mkdir -p ~/.kaggle
    !mv kaggle.json ~/.kaggle/
    !chmod 600 ~/.kaggle/kaggle.json
    print("kaggle.json başarıyla yüklendi.")
else:
    print("Kaggle API anahtarı zaten mevcut.")

print("\nAdım 1.5: Kaggle veri setleri (Eğitim için gerekli) kontrol ediliyor...")
base_dir_birds_check = "/content/datasets/birds/100-bird-species/train"
if not os.path.exists(base_dir_birds_check):
    print("Veri setleri /content/datasets altında bulunamadı. Yeniden indiriliyor...")
    !kaggle datasets download -d filiprejmus/randomizedbackground100birdspecies -p /content/datasets/birds --unzip -q
    !kaggle datasets download -d gpiosenka/butterfly-images40-species -p /content/datasets/butterflies --unzip -q
    print("Kaggle veri setleri indirildi.")
else:
    print("Veri setleri zaten /content/datasets klasöründe mevcut.")

# --- ADIM 2: OXFORD FLOWERS VERİ SETİ ---
print("\nAdım 2: Oxford Flowers (TFDS) veri seti yükleniyor...")
(ds_flowers_train, ds_flowers_valid), ds_info = tfds.load(
    'oxford_flowers102',
    split=['train', 'validation'],
    with_info=True,
    as_supervised=True
)
NUM_CLASSES_FLOWERS = ds_info.features['label'].num_classes

# --- ADIM 3: KAGGLE VERİ SETLERİNİ YÜKLEME ---
print("\nAdım 3: İndirilen Kaggle verileri 'tf.data.Dataset'e dönüştürülüyor...")
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 64

base_dir_birds = "/content/datasets/birds/100-bird-species"
ds_birds_train = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_birds, "train"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
ds_birds_valid = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_birds, "valid"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
NUM_CLASSES_BIRDS = len(ds_birds_train.class_names)

base_dir_butterflies = "/content/datasets/butterflies"
ds_butterflies_train = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_butterflies, "train"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
ds_butterflies_valid = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_butterflies, "valid"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
NUM_CLASSES_BUTTERFLIES = len(ds_butterflies_train.class_names)
TOTAL_CLASSES = NUM_CLASSES_BIRDS + NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS
print(f"Toplam Sınıf Sayısı: {TOTAL_CLASSES} (Kuş: {NUM_CLASSES_BIRDS}, Kelebek: {NUM_CLASSES_BUTTERFLIES}, Çiçek: {NUM_CLASSES_FLOWERS})")


# --- ADIM 4: VERİ BİRLEŞTİRME VE AUGMENTATION ---
print("\nAdım 4: Veri setleri birleştiriliyor ve Augmentation uygulanıyor...")
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip("horizontal"),
  tf.keras.layers.RandomRotation(0.1),
  tf.keras.layers.RandomZoom(0.1),
], name="data_augmentation")

def preprocess_base(image, label):
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    label = tf.cast(label, tf.int32)
    return image, label

def preprocess_train(image, label):
    image, label = preprocess_base(image, label)
    image = data_augmentation(image, training=True)
    return image, label

BUFFER_SIZE = 1000
offset_butterfly = tf.cast(0, tf.int32)
train_butterfly = ds_butterflies_train.unbatch().map(
    lambda img, lbl: (preprocess_train(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_butterfly)
).shuffle(BUFFER_SIZE)
valid_butterfly = ds_butterflies_valid.unbatch().map(preprocess_base)

offset_flower = tf.cast(NUM_CLASSES_BUTTERFLIES, tf.int32)
train_flower = ds_flowers_train.map(
    lambda img, lbl: (preprocess_train(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_flower)
).shuffle(BUFFER_SIZE)
valid_flower = ds_flowers_valid.map(lambda img, lbl: (preprocess_base(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_flower))

offset_bird = tf.cast(NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS, tf.int32)
train_bird = ds_birds_train.unbatch().map(
    lambda img, lbl: (preprocess_train(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_bird)
).shuffle(BUFFER_SIZE)
valid_bird = ds_birds_valid.unbatch().map(lambda img, lbl: (preprocess_base(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_bird))

choice_dataset = tf.data.Dataset.from_tensor_slices([train_butterfly, train_flower, train_bird])
meta_train_ds = choice_dataset.interleave(
    lambda x: x, cycle_length=3, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False
)
GLOBAL_BUFFER_SIZE = 2000
meta_train_ds = meta_train_ds.shuffle(GLOBAL_BUFFER_SIZE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

meta_valid_ds = valid_butterfly.concatenate(valid_flower).concatenate(valid_bird)
meta_valid_ds = meta_valid_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
print("Tüm veri setleri (train ve valid) yeniden oluşturuldu ve birleştirildi.")

# --- ADIM 8: İNCE AYAR (FINE-TUNING) ---
print("\nAdım 8: İnce Ayar (Fine-Tuning) başlıyor...")

# --- 1. Modeli Yükle ---
BASE_SAVE_DIR = "/content/drive/MyDrive/GoruntuIslemeProjesi"
BEST_MODEL_PATH = os.path.join(BASE_SAVE_DIR, "best_model.keras")
LATEST_CHECKPOINT_PATH = os.path.join(BASE_SAVE_DIR, "latest_checkpoint.weights.h5")
EPOCH_FILE_PATH = os.path.join(BASE_SAVE_DIR, "last_epoch.json")

model = None
if not os.path.exists(BEST_MODEL_PATH):
    print(f"HATA: '{BEST_MODEL_PATH}' bulunamadı. Eğitilmiş bir model yok.")
    print("Lütfen önce modeli eğittiğinizden (Adım 6) emin olun.")
else:
    try:
        model = load_model(BEST_MODEL_PATH)
        print(f"Model başarıyla yüklendi: {BEST_MODEL_PATH} (val_acc: ~%67.5)")
    except Exception as e:
        print(f"Model yüklenirken HATA oluştu: {e}")
        raise e

# --- 2. Öğrenme Oranını Düşür (HATA DÜZELTİLDİ) ---
NEW_LEARNING_RATE = 1e-5


model.optimizer.learning_rate = NEW_LEARNING_RATE

print(f"Modelin öğrenme oranı {NEW_LEARNING_RATE} olarak güncellendi.")

# --- 3. Başlangıç Epoch'unu Ayarla ---
initial_epoch = 47
try:
    if os.path.exists(EPOCH_FILE_PATH):
        with open(EPOCH_FILE_PATH, 'r') as f:
            data = json.load(f)
            initial_epoch = data.get('epoch', 46) + 1
    print(f"Kayıt dosyasına göre {initial_epoch}. epoch'tan devam edilecek.")

    if os.path.exists(LATEST_CHECKPOINT_PATH):
        model.load_weights(LATEST_CHECKPOINT_PATH)
        print(f"Ağırlıklar son kalınan yerden (latest_checkpoint) yüklendi.")
    else:
        print(f"latest_checkpoint bulunamadı, en iyi modelin (best_model) ağırlıklarıyla devam edilecek.")

except Exception as e:
    print(f"Epoch/Checkpoint dosyası okunamadı ({e}), {initial_epoch} (varsayılan) epoch'tan devam edilecek.")


# --- 4. Callback'leri Tanımla ---
best_model_checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1
)
latest_checkpoint_callback = ModelCheckpoint(
    LATEST_CHECKPOINT_PATH, save_weights_only=True, save_freq='epoch', verbose=0
)
class EpochSaver(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        try:
            with open(EPOCH_FILE_PATH, 'w') as f:
                json.dump({'epoch': epoch}, f)
        except Exception as e:
            print(f"\nEpoch dosyası kaydedilemedi: {e}")
epoch_saver_callback = EpochSaver()

early_stopping_finetune = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# --- 5. İnce Ayar Eğitimini Başlat ---
EPOCHS = 100

print(f"\n--- İNCE AYAR EĞİTİMİ {initial_epoch}. EPOCH'TAN BAŞLIYOR ---")
history_finetune = model.fit(
    meta_train_ds,
    epochs=EPOCHS,
    validation_data=meta_valid_ds,
    callbacks=[best_model_checkpoint, latest_checkpoint_callback, epoch_saver_callback, early_stopping_finetune],
    initial_epoch=initial_epoch
)

print(f"\n--- İNCE AYAR TAMAMLANDI ---")
print(f"En iyi model '{BEST_MODEL_PATH}' olarak Drive'a kaydedildi.")