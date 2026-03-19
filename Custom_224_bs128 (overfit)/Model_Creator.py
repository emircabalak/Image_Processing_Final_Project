# --- ADIM 0: KÜTÜPHANELER VE BAĞLANTILAR (224x224, BS:64) ---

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
import shutil # Klasör silmek için eklendi

print("Adım 0: Drive bağlantısı kuruluyor...")
drive.mount('/content/drive', force_remount=True)
print("Google Drive başarıyla bağlandı.")

# --- PROJE KLASÖRÜ ---
OLD_SAVE_DIR = "/content/drive/MyDrive/GoruntuIslemeProjesi_224_bs128"
if os.path.exists(OLD_SAVE_DIR):
    print(f"UYARI: '{OLD_SAVE_DIR}' klasörü bulundu ve temiz eğitim için siliniyor...")
    try:
        shutil.rmtree(OLD_SAVE_DIR)
        print("Eski proje klasörü başarıyla silindi.")
    except Exception as e:
        print(f"Klasör silinirken HATA oluştu: {e}")
        raise e

BASE_SAVE_DIR = "/content/drive/MyDrive/GoruntuIslemeProjesi_224_bs64_FINAL"
os.makedirs(BASE_SAVE_DIR, exist_ok=True)
print(f"'{BASE_SAVE_DIR}' klasörü temiz bir şekilde oluşturuldu.")


print("\nAdım 1: Kaggle API (kaggle.json) kurulumu...")
KAGGLE_JSON_PATH = '/root/.kaggle/kaggle.json'
if not os.path.exists(KAGGLE_JSON_PATH):
    print("Lütfen 'kaggle.json' dosyanızı seçin.")
    uploaded = files.upload()
    if 'kaggle.json' not in uploaded:
        raise Exception("'kaggle.json' yüklenmedi. Hücreyi yeniden çalıştırın.")
    !mkdir -p ~/.kaggle
    !mv kaggle.json ~/.kaggle/
    !chmod 600 ~/.kaggle/kaggle.json
    print("kaggle.json başarıyla yüklendi.")
else:
    print("kaggle.json zaten mevcut.")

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
(ds_flowers_train, ds_flowers_valid, ds_flowers_test), ds_info = tfds.load(
    'oxford_flowers102',
    split=['train', 'validation', 'test'],
    with_info=True,
    as_supervised=True
)
NUM_CLASSES_FLOWERS = ds_info.features['label'].num_classes

# --- ADIM 3: KAGGLE VERİ SETLERİNİ YÜKLEME ---
print("\nAdım 3: İndirilen Kaggle verileri 'tf.data.Dataset'e dönüştürülüyor...")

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
NUM_CLASSES_BIRDS = len(ds_birds_train.class_names)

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

# --- ADIM 4: VERİ BİRLEŞTİRME VE AUGMENTATION (224x224) ---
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

# --- ADIM 5: MODEL OLUŞTURMA VE DERLEME ---
print("\nAdım 5: 224x224 için 5-Bloklu model mimarisi sıfırdan oluşturuluyor...")
INPUT_SHAPE = IMAGE_SIZE + (3,)

def build_model(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    # Blok 1: (224x224) -> (112x112)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.25)(x)

    # Blok 2: (112x112) -> (56x56)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.3)(x)

    # Blok 3: (56x56) -> (28x28)
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)

    # Blok 4: (28x28) -> (14x14)
    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)

    # Blok 5: (14x14) -> (7x7)
    x = Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((2, 2))(x)
    x = Dropout(0.4)(x)

    # Sınıflandırma Bloğu
    x = Flatten()(x)
    x = Dense(1024, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

model = build_model(INPUT_SHAPE, TOTAL_CLASSES)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print("Model başarıyla oluşturuldu ve derlendi.")
model.summary()


# --- ADIM 6: EĞİTİM ---
print("\nAdım 6: Checkpoint'ler aranıyor ve eğitim başlatılıyor...")

BEST_MODEL_PATH = os.path.join(BASE_SAVE_DIR, "best_model.keras")
LATEST_CHECKPOINT_PATH = os.path.join(BASE_SAVE_DIR, "latest_checkpoint.weights.h5")
EPOCH_FILE_PATH = os.path.join(BASE_SAVE_DIR, "last_epoch.json")

initial_epoch = 0

if os.path.exists(LATEST_CHECKPOINT_PATH) and os.path.exists(EPOCH_FILE_PATH):
    print(f"Eski bir checkpoint bulundu: {LATEST_CHECKPOINT_PATH}")
    try:
        model.load_weights(LATEST_CHECKPOINT_PATH)
        print("Ağırlıklar (latest_checkpoint.weights.h5) başarıyla yüklendi.")
        with open(EPOCH_FILE_PATH, 'r') as f:
            data = json.load(f)
            initial_epoch = data.get('epoch', 0) + 1
        print(f"Eğitim {initial_epoch}. epoch'tan itibaren devam edecek.")
    except Exception as e:
        print(f"Checkpoint yüklenirken hata oluştu ({e}), eğitim 0. epoch'tan başlıyor.")
        initial_epoch = 0
else:
    print(f"Checkpoint bulunamadı ('{LATEST_CHECKPOINT_PATH}' yok). Eğitim 0. epoch'tan başlıyor.")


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

early_stopping = EarlyStopping(
    monitor='val_loss', patience=15,
    restore_best_weights=True, verbose=1
)

EPOCHS = 100

total_train_images = len(ds_birds_train.file_paths) + len(ds_butterflies_train.file_paths) + ds_info.splits['train'].num_examples
steps_per_epoch = int(np.ceil(total_train_images / BATCH_SIZE))

total_valid_images = len(ds_birds_valid.file_paths) + len(ds_butterflies_valid.file_paths) + ds_info.splits['validation'].num_examples
validation_steps = int(np.ceil(total_valid_images / BATCH_SIZE))

print(f"Hesaplanan: Toplam Eğitim Resmi: ~{total_train_images}, Adım/Epoch: {steps_per_epoch}")
print(f"Hesaplanan: Toplam Validasyon Resmi: ~{total_valid_images}, Adım/Epoch: {validation_steps}")

print(f"\n--- EĞİTİM (224x224, BS:64) {initial_epoch}. EPOCH'TAN BAŞLIYOR ---")
history = model.fit(
    meta_train_ds,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_data=meta_valid_ds,
    validation_steps=validation_steps,
    callbacks=[best_model_checkpoint, latest_checkpoint_callback, epoch_saver_callback, early_stopping],
    initial_epoch=initial_epoch
)

print(f"\n--- EĞİTİM TAMAMLANDI ---")
print(f"En iyi model '{BEST_MODEL_PATH}' olarak Drive'a kaydedildi.")