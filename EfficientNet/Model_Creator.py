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
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
import time
import shutil

print("Adım 0: Drive bağlantısı kuruluyor...")
drive.mount('/content/drive', force_remount=True)
print("Google Drive başarıyla bağlandı.")

# --- PROJE KLASÖRÜ ---
BASE_SAVE_DIR = "/content/drive/MyDrive/GoruntuIslemeProjesi_EfficientNet"
os.makedirs(BASE_SAVE_DIR, exist_ok=True)
print(f"Kayıt klasörü: '{BASE_SAVE_DIR}'")

# --- ADIM 1: KAGGLE API VE VERİ İNDİRME ---
print("\nAdım 1: Kaggle API (kaggle.json) kontrol ediliyor...")
KAGGLE_JSON_PATH = '/root/.kaggle/kaggle.json'
if not os.path.exists(KAGGLE_JSON_PATH):
    print("Lütfen 'kaggle.json' dosyanızı seçin.")
    uploaded = files.upload()
    if 'kaggle.json' not in uploaded: raise Exception("'kaggle.json' yüklenmedi.")
    !mkdir -p ~/.kaggle
    !mv kaggle.json ~/.kaggle/
    !chmod 600 ~/.kaggle/kaggle.json
    print("kaggle.json başarıyla yüklendi.")
else:
    print("kaggle.json zaten mevcut.")

print("\nAdım 1.5: Kaggle veri setleri kontrol ediliyor...")
base_dir_birds_check = "/content/datasets/birds/100-bird-species/train"
if not os.path.exists(base_dir_birds_check):
    print("Veri setleri indiriliyor...")
    !kaggle datasets download -d filiprejmus/randomizedbackground100birdspecies -p /content/datasets/birds --unzip -q
    !kaggle datasets download -d gpiosenka/butterfly-images40-species -p /content/datasets/butterflies --unzip -q
    print("Kaggle veri setleri indirildi.")
else:
    print("Veri setleri zaten /content/datasets klasöründe mevcut.")

# --- ADIM 2: OXFORD FLOWERS VERİ SETİ ---
print("\nAdım 2: Oxford Flowers (TFDS) veri seti yükleniyor...")
(ds_flowers_train, ds_flowers_valid, ds_flowers_test), ds_info = tfds.load(
    'oxford_flowers102',
    split=['train', 'validation', 'test'],
    with_info=True,
    as_supervised=True
)
NUM_CLASSES_FLOWERS = ds_info.features['label'].num_classes

# --- ADIM 3: KAGGLE VERİ SETLERİNİ YÜKLEME ---
print("\nAdım 3: İndirilen Kaggle verileri 'tf.data.Dataset'e dönüştürülüyor...")

# --- TRANSFER LEARNING İÇİN YENİ AYARLAR ---
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64        

# Kuş (265 Sınıf)
base_dir_birds = "/content/datasets/birds/100-bird-species"
ds_birds_train = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_birds, "train"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
ds_birds_valid = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_birds, "valid"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
NUM_CLASSES_BIRDS = len(ds_birds_train.class_names) # 265

# Kelebek (100 Sınıf)
base_dir_butterflies = "/content/datasets/butterflies"
ds_butterflies_train = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_butterflies, "train"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
ds_butterflies_valid = tf.keras.utils.image_dataset_from_directory(
    os.path.join(base_dir_butterflies, "valid"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int'
)
NUM_CLASSES_BUTTERFLIES = len(ds_butterflies_train.class_names) # 100
TOTAL_CLASSES = NUM_CLASSES_BIRDS + NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS # 467
print(f"Toplam Sınıf Sayısı: {TOTAL_CLASSES}")

# --- ADIM 4: VERİ BİRLEŞTİRME VE AUGMENTATION ---
print("\nAdım 4: Veri setleri birleştiriliyor...")
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip("horizontal"),
  tf.keras.layers.RandomRotation(0.1),
], name="data_augmentation")

def preprocess_base(image, label):
    image = tf.image.resize(image, IMAGE_SIZE)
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

offset_flower = tf.cast(NUM_CLASSES_BUTTERFLIES, tf.int32) # Offset = 100
train_flower = ds_flowers_train.map(
    lambda img, lbl: (preprocess_train(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_flower)
).shuffle(BUFFER_SIZE)
valid_flower = ds_flowers_valid.map(lambda img, lbl: (preprocess_base(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_flower))

offset_bird = tf.cast(NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS, tf.int32) # Offset = 202
train_bird = ds_birds_train.unbatch().map(
    lambda img, lbl: (preprocess_train(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_bird)
).shuffle(BUFFER_SIZE)
valid_bird = ds_birds_valid.unbatch().map(lambda img, lbl: (preprocess_base(img, lbl)[0], preprocess_base(img, lbl)[1] + offset_bird))

choice_dataset = tf.data.Dataset.from_tensor_slices([train_butterfly, train_flower, train_bird])
meta_train_ds = choice_dataset.interleave(
    lambda x: x, cycle_length=3, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False
)
GLOBAL_BUFFER_SIZE = 2000
meta_train_ds = meta_train_ds.shuffle(GLOBAL_BUFFER_SIZE).batch(BATCH_SIZE).repeat().prefetch(tf.data.AUTOTUNE)

meta_valid_ds = valid_butterfly.concatenate(valid_flower).concatenate(valid_bird)
meta_valid_ds = meta_valid_ds.batch(BATCH_SIZE).repeat().prefetch(tf.data.AUTOTUNE)
print("Tüm veri setleri (train ve valid) yeniden oluşturuldu ve birleştirildi.")

# --- ADIM 5: MODEL OLUŞTURMA (TRANSFER LEARNING) ---
print("\nAdım 5: EfficientNetB0 modeli (Transfer Learning) oluşturuluyor...")
INPUT_SHAPE = IMAGE_SIZE + (3,)

base_model = EfficientNetB0(
    include_top=False,     
    weights='imagenet',   
    input_shape=INPUT_SHAPE
)

base_model.trainable = False
print("EfficientNetB0 temel modeli donduruldu.")

inputs = Input(shape=INPUT_SHAPE)
x = efficientnet_preprocess(inputs)
x = base_model(x, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
outputs = Dense(TOTAL_CLASSES, activation='softmax')(x)

model = Model(inputs=inputs, outputs=outputs)

# --- ADIM 6A: FAZ 1 EĞİTİM (SADECE KAFANIN EĞİTİLMESİ) ---
print("\nAdım 6A: Faz 1 Eğitimi (Sadece 'Kafa' katmanı eğitilecek)...")

# Checkpoint yolları
BEST_MODEL_PATH = os.path.join(BASE_SAVE_DIR, "best_model.keras")
LATEST_CHECKPOINT_PATH = os.path.join(BASE_SAVE_DIR, "latest_checkpoint.weights.h5")
EPOCH_FILE_PATH = os.path.join(BASE_SAVE_DIR, "last_epoch.json")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Callback'ler
best_model_checkpoint = ModelCheckpoint(BEST_MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
latest_checkpoint_callback = ModelCheckpoint(LATEST_CHECKPOINT_PATH, save_weights_only=True, save_freq='epoch', verbose=0)
class EpochSaver(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        try:
            with open(EPOCH_FILE_PATH, 'w') as f: json.dump({'epoch': epoch}, f)
        except Exception as e: print(f"\nEpoch dosyası kaydedilemedi: {e}")
epoch_saver_callback = EpochSaver()
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)

total_train_images = len(ds_birds_train.file_paths) + len(ds_butterflies_train.file_paths) + ds_info.splits['train'].num_examples
steps_per_epoch = int(np.ceil(total_train_images / BATCH_SIZE))
total_valid_images = len(ds_birds_valid.file_paths) + len(ds_butterflies_valid.file_paths) + ds_info.splits['validation'].num_examples
validation_steps = int(np.ceil(total_valid_images / BATCH_SIZE))

print(f"Hesaplanan: Adım/Epoch: {steps_per_epoch}, Validasyon Adım/Epoch: {validation_steps}")

history_phase1 = model.fit(
    meta_train_ds,
    epochs=15,
    steps_per_epoch=steps_per_epoch,
    validation_data=meta_valid_ds,
    validation_steps=validation_steps,
    callbacks=[best_model_checkpoint, latest_checkpoint_callback, epoch_saver_callback, early_stopping],
    initial_epoch=0
)

print("\n--- FAZ 1 EĞİTİM TAMAMLANDI ---")


# --- ADIM 6B: FAZ 2 EĞİTİM (İNCE AYAR / FINE-TUNING) ---
print("\nAdım 6B: Faz 2 Eğitimi (İnce Ayar) başlıyor...")
print("Modelin son katmanları 'unfreeze' ediliyor...")

# Modeli en iyi noktadan geri yükle
model = load_model(BEST_MODEL_PATH)

# Temel modeli 'unfreeze' et
base_model.trainable = True

fine_tune_at = -30 # Son 30 katmanı aç

# Son 30'a kadar olan tüm katmanları dondur
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

print(f"Temel modelin son {abs(fine_tune_at)} katmanı ince ayar için açıldı.")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

early_stopping_finetune = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)

initial_epoch = 0
try:
    with open(EPOCH_FILE_PATH, 'r') as f:
        data = json.load(f)
        initial_epoch = data.get('epoch', 0) + 1
    print(f"İnce ayar {initial_epoch}. epoch'tan itibaren devam edecek.")
except Exception as e:
    print(f"Epoch dosyası okunamadı ({e}), ince ayar 0. epoch'tan başlıyor.")


print(f"\n--- İNCE AYAR (224x224, BS:64) {initial_epoch}. EPOCH'TAN BAŞLIYOR ---")
history_finetune = model.fit(
    meta_train_ds,
    epochs=50,
    steps_per_epoch=steps_per_epoch,
    validation_data=meta_valid_ds,
    validation_steps=validation_steps,
    callbacks=[best_model_checkpoint, latest_checkpoint_callback, epoch_saver_callback, early_stopping_finetune],
    initial_epoch=initial_epoch
)

print(f"\n--- TÜM EĞİTİM TAMAMLANDI ---")
print(f"En iyi model '{BEST_MODEL_PATH}' olarak Drive'a kaydedildi.")