import mne
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# =========================
# 1. تحميل ومعالجة البيانات
# =========================
files = [
    ('data/chb01_01.edf', 2996, 3036),
    ('data/chb01_02.edf', 2972, 3010),
    ('data/chb01_03.edf', 3369, 3378),
    ('data/chb01_04.edf', 1467, 1494),
    ('data/chb01_06.edf', 0, 0),
    ('data/chb01_07.edf', 0, 0),
    ('data/chb01_08.edf', 0, 0),
]

all_segments = []
all_labels   = []

for file_path, seizure_start, seizure_end in files:
    print("Processing:", file_path)
    raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
    raw.filter(l_freq=0.5, h_freq=40, verbose=False)
    data, _ = raw[:]
    data = (data - data.mean()) / data.std()
    sfreq = raw.info['sfreq']
    segment_length = int(sfreq * 1)
    step = int(segment_length * 0.5)

    for start in range(0, data.shape[1] - segment_length, step):
        seg = data[:, start:start + segment_length]
        t_start = start / sfreq
        t_end   = t_start + 1
        overlap = max(0, min(t_end, seizure_end) - max(t_start, seizure_start))
        label = 1 if overlap >= 0.5 else 0
        all_segments.append(seg)
        all_labels.append(label)

        if label == 1:
            noise = np.random.normal(0, 0.01, seg.shape)
            all_segments.append(seg + noise)
            all_labels.append(1)

X = np.array(all_segments)
y = np.array(all_labels)
print("Data shape:", X.shape)
print("Labels:", np.unique(y, return_counts=True))

# =========================
# 2. تجهيز البيانات لـ CNN
# =========================
X = X[..., np.newaxis]
print("New shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 3. حساب class weights
# =========================
weights = compute_class_weight('balanced', classes=np.array([0,1]), y=y_train)
class_weight = {0: weights[0], 1: weights[1]}
print("Class weights:", class_weight)

# =========================
# 4. بناء CNN
# =========================
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=X_train.shape[1:]),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# =========================
# 5. التدريب
# =========================
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("Training CNN...")
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test),
    class_weight=class_weight,
    callbacks=[early_stop]
)

# =========================
# 6. التقييم
# =========================
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("\nTest Accuracy:", round(acc*100, 2), "%")

y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
print("\n=== Final Result ===")
print(classification_report(y_test, y_pred, target_names=["Normal", "Seizure"]))

# =========================
# 7. حفظ النموذج
# =========================
model.save("cnn_seizure_model.keras")
print("Model saved!")