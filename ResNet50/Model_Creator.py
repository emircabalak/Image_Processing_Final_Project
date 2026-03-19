# --- ADIM 0: RESNET50 İÇİN KURULUM VE BAĞLANTILAR ---

print("Adım 0: Kütüphaneler ve ResNet ön işleyicileri yükleniyor...")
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
# ResNet50 ve özel ön işleme fonksiyonu
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

print("Adım 0: Drive bağlantısı kuruluyor...")
drive.mount('/content/drive', force_remount=True)

# --- PROJE KLASÖRÜ ---
BASE_SAVE_DIR = "/content/drive/MyDrive/GoruntuIslemeProjesi_ResNet50"
os.makedirs(BASE_SAVE_DIR, exist_ok=True)
print(f"Kayıt klasörü ayarlandı: '{BASE_SAVE_DIR}'")

# --- ADIM 1: KAGGLE API VE VERİ İNDİRME ---
print("\nAdım 1: Kaggle API kontrol ediliyor...")
KAGGLE_JSON_PATH = '/root/.kaggle/kaggle.json'
if not os.path.exists(KAGGLE_JSON_PATH):
    print("Lütfen 'kaggle.json' dosyanızı seçin.")
    uploaded = files.upload()
    if 'kaggle.json' not in uploaded: raise Exception("'kaggle.json' yüklenmedi.")
    !mkdir -p ~/.kaggle
    !mv kaggle.json ~/.kaggle/
    !chmod 600 ~/.kaggle/kaggle.json
    print("kaggle.json yüklendi.")
else:
    print("kaggle.json mevcut.")

print("\nAdım 1.5: Veri setleri kontrol ediliyor...")
base_dir_birds_check = "/content/datasets/birds/100-bird-species/train"
if not os.path.exists(base_dir_birds_check):
    print("Veri setleri indiriliyor...")
    !kaggle datasets download -d filiprejmus/randomizedbackground100birdspecies -p /content/datasets/birds --unzip -q
    !kaggle datasets download -d gpiosenka/butterfly-images40-species -p /content/datasets/butterflies --unzip -q
    print("İndirme tamamlandı.")
else:
    print("Veri setleri zaten mevcut.")

# --- ADIM 2 & 3: VERİ YÜKLEME ---
print("\nAdım 2 & 3: Veri setleri (TFDS ve Klasörler) yükleniyor...")
IMAGE_SIZE = (224, 224) 
BATCH_SIZE = 64        #

# Oxford Flowers
(ds_flowers_train, ds_flowers_valid), ds_info = tfds.load(
    'oxford_flowers102', split=['train', 'validation'], with_info=True, as_supervised=True
)
NUM_CLASSES_FLOWERS = ds_info.features['label'].num_classes

# Kaggle Datasets
base_dir_birds = "/content/datasets/birds/100-bird-species"
ds_birds_train = tf.keras.utils.image_dataset_from_directory(os.path.join(base_dir_birds, "train"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int', verbose=0)
ds_birds_valid = tf.keras.utils.image_dataset_from_directory(os.path.join(base_dir_birds, "valid"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int', verbose=0)
NUM_CLASSES_BIRDS = len(ds_birds_train.class_names)

base_dir_butterflies = "/content/datasets/butterflies"
ds_butterflies_train = tf.keras.utils.image_dataset_from_directory(os.path.join(base_dir_butterflies, "train"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int', verbose=0)
ds_butterflies_valid = tf.keras.utils.image_dataset_from_directory(os.path.join(base_dir_butterflies, "valid"), image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, label_mode='int', verbose=0)
NUM_CLASSES_BUTTERFLIES = len(ds_butterflies_train.class_names)

TOTAL_CLASSES = NUM_CLASSES_BIRDS + NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS
print(f"Toplam Sınıf: {TOTAL_CLASSES} (Kuş: {NUM_CLASSES_BIRDS}, Kelebek: {NUM_CLASSES_BUTTERFLIES}, Çiçek: {NUM_CLASSES_FLOWERS})")

# --- ADIM 4: PIPELINE VE AUGMENTATION ---
print("\nAdım 4: Veri hattı (Pipeline) oluşturuluyor...")
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip("horizontal"),
  tf.keras.layers.RandomRotation(0.1),
  tf.keras.layers.RandomZoom(0.1),
], name="data_augmentation")

def preprocess_base(image, label):
    image = tf.image.resize(image, IMAGE_SIZE)
    image = resnet_preprocess(image)
    label = tf.cast(label, tf.int32)
    return image, label

def preprocess_train(image, label):
    image, label = preprocess_base(image, label)
    image = data_augmentation(image, training=True)
    return image, label

BUFFER_SIZE = 1000
offset_butterfly = tf.cast(0, tf.int32)
train_butterfly = ds_butterflies_train.unbatch().map(lambda x,y: (preprocess_train(x,y)[0], preprocess_base(x,y)[1] + offset_butterfly)).shuffle(BUFFER_SIZE)
valid_butterfly = ds_butterflies_valid.unbatch().map(preprocess_base)

offset_flower = tf.cast(NUM_CLASSES_BUTTERFLIES, tf.int32)
train_flower = ds_flowers_train.map(lambda x,y: (preprocess_train(x,y)[0], preprocess_base(x,y)[1] + offset_flower)).shuffle(BUFFER_SIZE)
valid_flower = ds_flowers_valid.map(lambda x,y: (preprocess_base(x,y)[0], preprocess_base(x,y)[1] + offset_flower))

offset_bird = tf.cast(NUM_CLASSES_BUTTERFLIES + NUM_CLASSES_FLOWERS, tf.int32)
train_bird = ds_birds_train.unbatch().map(lambda x,y: (preprocess_train(x,y)[0], preprocess_base(x,y)[1] + offset_bird)).shuffle(BUFFER_SIZE)
valid_bird = ds_birds_valid.unbatch().map(lambda x,y: (preprocess_base(x,y)[0], preprocess_base(x,y)[1] + offset_bird))

choice_dataset = tf.data.Dataset.from_tensor_slices([train_butterfly, train_flower, train_bird])
meta_train_ds = choice_dataset.interleave(lambda x: x, cycle_length=3, num_parallel_calls=tf.data.AUTOTUNE, deterministic=False)
meta_train_ds = meta_train_ds.shuffle(2000).batch(BATCH_SIZE).repeat().prefetch(tf.data.AUTOTUNE)

meta_valid_ds = valid_butterfly.concatenate(valid_flower).concatenate(valid_bird).batch(BATCH_SIZE).repeat().prefetch(tf.data.AUTOTUNE)

# --- ADIM 5: RESNET50 MODELİ OLUŞTURMA ---
print("\nAdım 5: ResNet50 modeli oluşturuluyor...")
base_model = ResNet50(include_top=False, weights='imagenet', input_shape=IMAGE_SIZE+(3,))
base_model.trainable = False 

inputs = Input(shape=IMAGE_SIZE+(3,))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
outputs = Dense(TOTAL_CLASSES, activation='softmax')(x)

model = Model(inputs=inputs, outputs=outputs)

# --- ADIM 6A: FAZ 1 EĞİTİM (SADECE KAFA) ---
print("\n--- FAZ 1 EĞİTİM BAŞLIYOR (ResNet50 Kafa) ---")
BEST_MODEL_PATH = os.path.join(BASE_SAVE_DIR, "best_model_resnet.keras")
EPOCH_FILE_PATH = os.path.join(BASE_SAVE_DIR, "last_epoch.json")

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Hesaplamalar
total_train_images = len(ds_birds_train.file_paths) + len(ds_butterflies_train.file_paths) + ds_info.splits['train'].num_examples
steps_per_epoch = int(np.ceil(total_train_images / BATCH_SIZE))
total_valid_images = len(ds_birds_valid.file_paths) + len(ds_butterflies_valid.file_paths) + ds_info.splits['validation'].num_examples
validation_steps = int(np.ceil(total_valid_images / BATCH_SIZE))

callbacks_phase1 = [
    ModelCheckpoint(BEST_MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
]

history_p1 = model.fit(
    meta_train_ds, epochs=15, steps_per_epoch=steps_per_epoch,
    validation_data=meta_valid_ds, validation_steps=validation_steps,
    callbacks=callbacks_phase1
)

# --- ADIM 6B: FAZ 2 EĞİTİM (İNCE AYAR) ---
print("\n--- FAZ 2 İNCE AYAR BAŞLIYOR (Fine-Tuning) ---")
model = load_model(BEST_MODEL_PATH) 
base_model.trainable = True # Kilidi aç

# Son 40 katmanı aç (ResNet'in son bloğu)
fine_tune_at = -40
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False
print(f"ResNet50'nin son {abs(fine_tune_at)} katmanı ince ayar için açıldı.")

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), # Çok düşük LR
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])

callbacks_phase2 = [
    ModelCheckpoint(BEST_MODEL_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1),
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda epoch, logs: json.dump({'epoch': epoch}, open(EPOCH_FILE_PATH, 'w')))
]

history_p2 = model.fit(
    meta_train_ds, epochs=50, steps_per_epoch=steps_per_epoch,
    validation_data=meta_valid_ds, validation_steps=validation_steps,
    callbacks=callbacks_phase2, initial_epoch=0
)

print(f"\nResNet50 Eğitimi Tamamlandı. En iyi model: {BEST_MODEL_PATH}")