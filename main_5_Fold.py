import os
import glob
import numpy as np
import tensorflow as tf
import time
from sklearn.model_selection import StratifiedKFold, train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras import backend as K

from utils import evaluate_model, display_history, show_random_test_prediction, save_cv_results_to_txt

from model_LCSFAN import LCSFAN
MODEL_NAME = "LCSFAN"  
# =====================================================
# Dataset selection
# =====================================================
dataset = 'AID'  # UC, AID, EuroSAT, NWPU
dataset_path = "Datasets/" + dataset

if dataset == 'AID':
    num_class = 30
elif dataset == 'NWPU':
    num_class = 45
elif dataset == 'UC':
    num_class = 21
else:
    raise ValueError("Incorrect Dataset")


# =====================================================
# Parameters
# =====================================================
IMG_SIZE = (64, 64)
SEED = 123
N_FOLDS = 5
BATCH_SIZE = 16
EPOCHS = 100

# =====================================================
# Load image paths and labels using glob
# =====================================================
class_names = sorted([
    d for d in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, d))
])

num_classes = len(class_names)
class_to_index = {name: i for i, name in enumerate(class_names)}

image_paths = []
labels = []

for class_name in class_names:
    class_dir = os.path.join(dataset_path, class_name)

    files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"]:
        files.extend(glob.glob(os.path.join(class_dir, ext)))

    for file_path in files:
        image_paths.append(file_path)
        labels.append(class_to_index[class_name])

image_paths = np.array(image_paths)
labels = np.array(labels, dtype=np.int32)

print("Dataset:", dataset)
print("Classes:", class_names)
print("Number of classes:", num_classes)
print("Total images:", len(image_paths))


# =====================================================
# Load images into memory
# =====================================================
X = np.zeros((len(image_paths), IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)

for i, file_path in enumerate(image_paths):
    img = tf.keras.utils.load_img(file_path, target_size=IMG_SIZE)
    img = tf.keras.utils.img_to_array(img)
    X[i] = img / 255.0

print("X shape:", X.shape)
print("labels shape:", labels.shape)


# =====================================================
# Function: sample report per fold
# =====================================================
def print_sample_report(y_train, y_val, y_test, labels, class_names):
    sample_report = f"{'class':^25}{'train_num':^12}{'val_num':^12}{'test_num':^12}{'total':^12}\n"
    sample_report += "-" * 73 + "\n"

    for i, cls_name in enumerate(class_names):
        train_count = np.sum(y_train == i)
        val_count   = np.sum(y_val == i)
        test_count  = np.sum(y_test == i)
        total_count = np.sum(labels == i)

        sample_report += f"{cls_name:^25}{train_count:^12}{val_count:^12}{test_count:^12}{total_count:^12}\n"

    sample_report += "-" * 73 + "\n"
    sample_report += f"{'total':^25}{len(y_train):^12}{len(y_val):^12}{len(y_test):^12}{len(labels):^12}"

    print(sample_report)


# =====================================================
# Function: build selected model
# =====================================================
def build_selected_model(model_name, input_shape, num_classes):
       return  LCSFAN(input_shape=input_shape, 
                     num_classes=num_classes)    
   
    

# =====================================================
# 5-fold cross-validation setup
# =====================================================
skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)

all_results = []
all_test_indices = []


# =====================================================
# Start 5-fold cross-validation
# =====================================================
test_time = []
for fold, (train_val_idx, test_idx) in enumerate(skf.split(X, labels), start=1):

    print("\n" + "=" * 80)
    print(f"Fold {fold}/{N_FOLDS}")
    print("=" * 80)

    # -----------------------------------------------------
    # Split remaining 80% into 70% train and 10% validation
    # Validation ratio inside train_val = 10 / 80 = 0.125
    # -----------------------------------------------------
    train_val_labels = labels[train_val_idx]

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.125,
        random_state=SEED + fold,
        stratify=train_val_labels
    )

    # Store test indices to verify non-overlap later
    all_test_indices.extend(test_idx)

    # -----------------------------------------------------
    # Prepare data
    # -----------------------------------------------------
    X_train = X[train_idx]
    X_val   = X[val_idx]
    X_test  = X[test_idx]

    y_train_lbl = labels[train_idx]
    y_val_lbl   = labels[val_idx]
    y_test_lbl  = labels[test_idx]

    y_train = tf.keras.utils.to_categorical(y_train_lbl, num_classes=num_classes)
    y_val   = tf.keras.utils.to_categorical(y_val_lbl, num_classes=num_classes)
    y_test  = tf.keras.utils.to_categorical(y_test_lbl, num_classes=num_classes)
    
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("X_test: ", X_test.shape)
    print("y_test: ", y_test.shape)
    

    print_sample_report(
        y_train_lbl,
        y_val_lbl,
        y_test_lbl,
        labels,
        class_names
    )
    

    # -----------------------------------------------------
    # Clear previous graph/model
    # -----------------------------------------------------
    K.clear_session()

    # -----------------------------------------------------
    # Build fresh model for this fold
    # -----------------------------------------------------
    model = build_selected_model(
        model_name=MODEL_NAME,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        num_classes=num_classes
    )

    if fold == 1:
        model.summary()
        

    # -----------------------------------------------------
    # Callbacks
    # -----------------------------------------------------
    os.makedirs("Model_Weights", exist_ok=True)

    weight_path = f"Model_Weights/best_model_{dataset}_{MODEL_NAME}_fold{fold}.h5"

    checkpoint = ModelCheckpoint(
        weight_path,
        monitor="val_accuracy",
        save_best_only=True,
        save_weights_only=True,
        verbose=1
    )

    lr_callback = ReduceLROnPlateau(
        monitor="val_accuracy",
        factor=0.5,
        patience=10,
        min_lr=1e-5,
        verbose=1
    )

    # -----------------------------------------------------
    # Train
    # -----------------------------------------------------
    
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=1,
        callbacks=[checkpoint, lr_callback]
    )

    display_history(history)
    
    # -----------------------------------------------------
    # Load best weights and evaluate
    # -----------------------------------------------------
    model.load_weights(weight_path)

    
    oa, aa, kappa, cm, each_acc = evaluate_model(
        model,
        X_test,
        y_test,
        class_names
    )
    
    tic = time.perf_counter()
    probs = model.predict(X_test, verbose=1)
    toc = time.perf_counter()
    
    #print(f"Elapsed time is {toc - tic:.6f} seconds.")
    test_time.append(toc-tic)
    
    
    show_random_test_prediction(
        model,
        X_test,
        y_test,
        class_names
    )
    

    # -----------------------------------------------------
    # Save fold results
    # -----------------------------------------------------
    
    all_results.append({
        "fold": fold,
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "cm": cm,
        "each_acc": each_acc
    })
    


# =====================================================
# Verify test-set non-overlap
# =====================================================
all_test_indices = np.array(all_test_indices)

print("\n" + "=" * 80)
print("Test Set Verification")
print("=" * 80)

print("Total test appearances:", len(all_test_indices))
print("Unique test images:", len(np.unique(all_test_indices)))
print("Total dataset images:", len(X))

if len(np.unique(all_test_indices)) == len(X):
    print("Correct: each image appears in the test set exactly once.")
else:
    print("Warning: some test images are repeated or missing.")


# =====================================================
# Final 5-fold summary
# =====================================================
oa_values = np.array([r["oa"] for r in all_results])
aa_values = np.array([r["aa"] for r in all_results])
kappa_values = np.array([r["kappa"] for r in all_results])

print("\n" + "=" * 80)
print("5-Fold Cross-Validation Results")
print("=" * 80)

print(f"Dataset: {dataset}")
print(f"Model:   {MODEL_NAME}")
print(f"OA:      {oa_values.mean() * 100:.2f} ± {oa_values.std() * 100:.2f}")
print(f"AA:      {aa_values.mean() * 100:.2f} ± {aa_values.std() * 100:.2f}")
print(f"Kappa:   {kappa_values.mean() * 100:.2f} ± {kappa_values.std() * 100:.2f}")

print("\nPer-fold results:")
for r in all_results:
    print(
        f"Fold {r['fold']}: "
        f"OA={r['oa'] * 100:.2f}%, "
        f"AA={r['aa'] * 100:.2f}%, "
        f"Kappa={r['kappa'] * 100:.2f}"
    )
    

os.makedirs("Results", exist_ok=True)

report_text, f1_mean, f1_std = save_cv_results_to_txt(
    all_results=all_results,
    dataset=dataset,
    model_name=MODEL_NAME,
    class_names=class_names,
    output_path=f"Results/{dataset}_{MODEL_NAME}_5fold_results.txt"
)

avg_infer = np.mean(test_time)
print(f"Inference time is {avg_infer:.6f} seconds.")
