import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, confusion_matrix, cohen_kappa_score, classification_report


def AA_andEachClassAccuracy(confusion_matrix):
    """
    Computes per-class accuracy and average accuracy.
    """
    each_acc = np.zeros(confusion_matrix.shape[0])

    for i in range(confusion_matrix.shape[0]):
        total = np.sum(confusion_matrix[i, :])
        if total == 0:
            each_acc[i] = 0
        else:
            each_acc[i] = confusion_matrix[i, i] / total

    average_acc = np.mean(each_acc)

    return each_acc, average_acc


def evaluate_model(model, X_test, y_test, class_names):
    """
    Evaluate a trained model directly using NumPy test data.

    Parameters
    ----------
    model : keras.Model
        Trained model.

    X_test : np.ndarray
        Test images, shape = (N, H, W, C).

    y_test : np.ndarray
        Test labels. Can be one-hot encoded or integer labels.

    class_names : list
        List of class names.

    Returns
    -------
    oa : float
        Overall accuracy.

    aa : float
        Average accuracy.

    kappa : float
        Cohen's kappa score.

    cm : np.ndarray
        Confusion matrix.

    each_acc : np.ndarray
        Per-class accuracy.
    """

    # -----------------------------
    # Convert y_test if one-hot
    # -----------------------------
    if y_test.ndim == 2:
        y_true = np.argmax(y_test, axis=1)
    else:
        y_true = y_test.astype(int)

    # -----------------------------
    # Predict directly from X_test
    # -----------------------------
    probs = model.predict(X_test, verbose=1)

    # If model output is complex, convert to magnitude
    if np.iscomplexobj(probs):
        probs = np.abs(probs)

    y_pred = np.argmax(probs, axis=1)

    # -----------------------------
    # Overall Accuracy
    # -----------------------------
    oa = accuracy_score(y_true, y_pred)

    # -----------------------------
    # Confusion Matrix
    # -----------------------------
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=range(len(class_names))
    )

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False
    )
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

    # -----------------------------
    # Average Accuracy
    # -----------------------------
    each_acc, aa = AA_andEachClassAccuracy(cm)

    # -----------------------------
    # Cohen's Kappa
    # -----------------------------
    kappa = cohen_kappa_score(y_true, y_pred)

    # -----------------------------
    # Print results
    # -----------------------------
    print(f"Overall Accuracy (OA): {oa * 100:.2f}%")
    print(f"Average Accuracy (AA): {aa * 100:.2f}%")
    print(f"Kappa Score: {kappa * 100:.2f}")

    print("\nPer-class Accuracy:")
    for cls_name, acc in zip(class_names, each_acc):
        print(f"{cls_name:25s}: {acc * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    ))

    return oa, aa, kappa, cm, each_acc



def show_random_test_prediction(model, X_test, y_test, class_names):
    """
    Show one random test image with predicted and true class.

    Parameters
    ----------
    model : keras.Model
        Trained model.

    X_test : np.ndarray
        Test images, shape = (N, H, W, C).

    y_test : np.ndarray
        Test labels. Can be one-hot encoded or integer labels.

    class_names : list
        Class names.
    """

    # -----------------------------
    # Pick random sample
    # -----------------------------
    idx = np.random.randint(0, len(X_test))

    img = X_test[idx]

    # -----------------------------
    # Get true label
    # -----------------------------
    label = y_test[idx]

    if label.ndim == 0:
        true_id = int(label)
    else:
        true_id = int(np.argmax(label))

    true_name = class_names[true_id]

    # -----------------------------
    # Predict
    # -----------------------------
    probs = model.predict(img[None, ...], verbose=0)

    # If output is complex, convert to magnitude
    if np.iscomplexobj(probs):
        probs = np.abs(probs)

    pred_id = int(np.argmax(probs[0]))
    pred_name = class_names[pred_id]
    conf = float(np.max(probs[0]))

    # -----------------------------
    # Visualize
    # -----------------------------
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.axis("off")

    color = "green" if pred_id == true_id else "red"

    plt.title(
        f"Pred: {pred_name} (p={conf:.3f})\nTrue: {true_name}",
        color=color,
        fontsize=12
    )

    plt.show()


def display_history(history):
    # Retrieve loss and accuracy data
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    epochs = range(1, len(loss) + 1)
    
    # Create a figure with 2 horizontal subplots
    plt.figure(figsize=(12, 5))
    
    # Subplot for training and validation loss
    plt.subplot(1, 2, 1)  # 1 row, 2 columns, first subplot
    plt.plot(epochs, loss, 'y', label='Training loss')
    plt.plot(epochs, val_loss, 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Subplot for training and validation accuracy
    plt.subplot(1, 2, 2)  # 1 row, 2 columns, second subplot
    plt.plot(epochs, acc, 'y', label='Training accuracy')
    plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    # Show the combined figure
    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()
    
    
    # Get training history
    val_acc = history.history['val_accuracy']
    best_epoch = np.argmax(val_acc)
    best_val = val_acc[best_epoch]

    
    # Plot Accuracy
    plt.figure(figsize=(10, 4))
    plt.plot(history.history['accuracy'], 'y', label='Train Acc')
    plt.plot(val_acc, 'r', label='Val Acc')
    
    # Mark best epoch
    plt.axvline(best_epoch, color='k', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    plt.scatter(best_epoch, best_val, color='black')
    plt.text(best_epoch, best_val, f"{best_val:.2f}", fontsize=10, color='black', va='bottom')
    
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
    

def per_class_f1_from_cm(cm):
    """
    Compute per-class F1-score from a confusion matrix.
    Rows = true classes, columns = predicted classes.
    """
    num_classes = cm.shape[0]
    f1_scores = np.zeros(num_classes, dtype=np.float32)

    for i in range(num_classes):
        tp = cm[i, i]
        fp = np.sum(cm[:, i]) - tp
        fn = np.sum(cm[i, :]) - tp

        denom = (2 * tp) + fp + fn

        if denom == 0:
            f1_scores[i] = 0.0
        else:
            f1_scores[i] = (2 * tp) / denom

    return f1_scores

def save_cv_results_to_txt(
    all_results,
    dataset,
    model_name,
    class_names,
    output_path="cv_results.txt"
):
    """
    Save 5-fold cross-validation results to a text file.
    Includes OA, AA, Kappa, per-fold results, and per-class F1-score mean ± std.
    """

    oa_values = np.array([r["oa"] for r in all_results])
    aa_values = np.array([r["aa"] for r in all_results])
    kappa_values = np.array([r["kappa"] for r in all_results])

    # -----------------------------------------------------
    # Per-class F1-score for each fold
    # -----------------------------------------------------
    f1_all_folds = []

    for r in all_results:
        cm = r["cm"]
        f1_scores = per_class_f1_from_cm(cm)
        f1_all_folds.append(f1_scores)

    f1_all_folds = np.array(f1_all_folds)   # shape: (num_folds, num_classes)

    f1_mean = np.mean(f1_all_folds, axis=0)
    f1_std  = np.std(f1_all_folds, axis=0)

    # -----------------------------------------------------
    # Per-class accuracy for each fold, if available
    # -----------------------------------------------------
    each_acc_all_folds = np.array([r["each_acc"] for r in all_results])

    acc_mean = np.mean(each_acc_all_folds, axis=0)
    acc_std  = np.std(each_acc_all_folds, axis=0)

    # -----------------------------------------------------
    # Build text report
    # -----------------------------------------------------
    lines = []

    lines.append("=" * 80)
    lines.append("5-Fold Cross-Validation Results")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Dataset: {dataset}")
    lines.append(f"Model:   {model_name}")
    lines.append("")
    lines.append(f"OA:      {oa_values.mean() * 100:.2f} ± {oa_values.std() * 100:.2f}")
    lines.append(f"AA:      {aa_values.mean() * 100:.2f} ± {aa_values.std() * 100:.2f}")
    lines.append(f"Kappa:   {kappa_values.mean() * 100:.2f} ± {kappa_values.std() * 100:.2f}")
    lines.append("")

    lines.append("Per-fold results:")
    for r in all_results:
        lines.append(
            f"Fold {r['fold']}: "
            f"OA={r['oa'] * 100:.2f}%, "
            f"AA={r['aa'] * 100:.2f}%, "
            f"Kappa={r['kappa'] * 100:.2f}"
        )

    lines.append("")
    lines.append("=" * 80)
    lines.append("Per-Class Accuracy and F1-Score")
    lines.append("=" * 80)
    lines.append("")
    lines.append(
        f"{'Class':<30}"
        f"{'Acc Mean ± Std (%)':>25}"
        f"{'F1 Mean ± Std (%)':>25}"
    )
    lines.append("-" * 80)

    for i, cls_name in enumerate(class_names):
        lines.append(
            f"{cls_name:<30}"
            f"{acc_mean[i] * 100:>10.2f} ± {acc_std[i] * 100:<8.2f}"
            f"{f1_mean[i] * 100:>10.2f} ± {f1_std[i] * 100:<8.2f}"
        )

    lines.append("-" * 80)
    lines.append(
        f"{'Mean':<30}"
        f"{np.mean(acc_mean) * 100:>10.2f} ± {np.mean(acc_std) * 100:<8.2f}"
        f"{np.mean(f1_mean) * 100:>10.2f} ± {np.mean(f1_std) * 100:<8.2f}"
    )

    report_text = "\n".join(lines)

    # -----------------------------------------------------
    # Save to file
    # -----------------------------------------------------
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nResults saved to: {output_path}")

    return report_text, f1_mean, f1_std

