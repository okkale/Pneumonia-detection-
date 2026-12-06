# CNN-Driven Pneumonia Detection Using Explainable AI Methods

**First-Author Publication — IEEE CCGE 2026**  
📄 [Read Published Paper (DOI: 10.1109/CCGE67142.2026.11581828)](https://doi.org/10.1109/CCGE67142.2026.11581828)

A deep learning and Explainable AI (XAI) benchmarking study on **21,593 chest X-ray (CXR) images** that investigates a core barrier to clinical AI adoption: the **Speed-vs-Fidelity trade-off**. We compare three transfer-learning CNN architectures (**ResNet50V2, VGG16, VGG19**) and systematically evaluate **Grad-CAM**, **LIME**, and **KernelSHAP** for diagnostic interpretability, stability, and clinical practicality.

---

## Key Highlights

*   **Best Classifier:** **ResNet50V2** achieved **~93% accuracy** and **0.960 ROC-AUC**, outperforming VGG16 (~88%) and VGG19 (~85%) with lower parameter overhead and faster convergence.
*   **Dataset Scale:** Evaluated on **21,593 chest X-ray images** (COVID-19 Radiography Database) across strict train/validation/test splits.
*   **XAI Benchmark:** Quantitatively and qualitatively contrasts fast saliency/perturbation methods (**Grad-CAM**, **LIME**) against high-fidelity game-theoretic attribution (**KernelSHAP**, `n_samples=5000`).
*   **Core Finding:** Predictive accuracy alone is insufficient for clinical deployment—current off-the-shelf XAI methods force clinicians to choose between fast, coarse/unstable explanations and faithful but computationally prohibitive ones.

---

## Model Benchmark Results

All architectures were implemented in **Keras** with ImageNet pre-trained weights and a custom binary classification head (`GlobalAveragePooling2D` → `Dense(ReLU)` → `Dense(Sigmoid)`).

| Model | Accuracy | Parameter Overhead | Training Speed | Gradient Handling |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet50V2** | **~93%** | Lower | Faster | Strong (Residual Skip Connections) |
| **VGG16** | ~88% | Higher | Slow | Weak |
| **VGG19** | ~85% | Very High | Slow | Moderate |

### ResNet50V2 Diagnostic Performance
*   **ROC-AUC:** **0.960**
*   **Confusion Matrix Breakdown (% of Test Set):**
    *   **True Normal (TN):** 47.6%
    *   **True Pneumonia (TP):** 42.0%
    *   **False Positive (Normal → Pneumonia):** 2.6%
    *   **False Negative (Pneumonia → Normal):** 7.8%

| Confusion Matrix | ROC Curve (AUC = 0.960) |
| :---: | :---: |
| ![ResNet50V2 Confusion Matrix](assets/confusion_matrix.png) | ![ResNet50V2 ROC Curve](assets/roc_curve.png) |

---

## Explainable AI (XAI) Speed-vs-Fidelity Comparison

To move beyond cherry-picked visual overlays, all three XAI baselines were implemented with fixed, reproducible configurations on **ResNet50V2**:

| XAI Method | Implementation & Hyperparameters | Strengths | Clinical Limitations |
| :--- | :--- | :--- | :--- |
| **Grad-CAM** | Target layer: `conv5_block3_out` (ResNet50V2) / `block5_conv4` (VGG) | Computationally fast; highlights broad lung opacity regions | Coarse spatial resolution; limited fine-grained fidelity |
| **LIME** | `quickshift` segmentation (`kernel_size=4`, `max_dist=200`, `num_samples=1000`) | Captures localized superpixel contributions and pulmonary texture cues | Sensitive to segmentation hyperparameters; unstable across runs |
| **KernelSHAP** | Perturbation baseline with `n_samples=5000` | Theoretically grounded, globally consistent pixel-level attributions; suppresses background noise | Computationally expensive; long runtimes make real-time clinical use impractical |

![Grad-CAM, LIME, and SHAP Visualizations on ResNet50V2](assets/xai_comparison.png)

---

## Dataset & Preprocessing Pipeline

*   **Source:** COVID-19 Radiography Database (Tawsifur Rahman) — **21,593 total images**
*   **Data Splits:**
    *   **Training Set:** 16,810 images
    *   **Validation Set:** 2,038 images
    *   **Test Set:** 2,745 images
*   **Preprocessing:**
    1. Resized all CXR images to `224 × 224` pixels.
    2. Converted single-channel grayscale scans to 3-channel RGB for ImageNet backbone compatibility.
    3. Normalized pixel intensities to `[0, 1]` by dividing by `255`.
    4. Applied training-only data augmentation: random horizontal flip, random rotation (`±10°`), and random zoom (`±10%`).
*   **Training Configuration:** Adam optimizer (`lr = 1e-4`), Binary Cross-Entropy loss, `25` epochs per architecture.

---

## Repository Structure

## Repository Structure

```text
.
├── assets/                     # Confusion matrix, ROC curve, and Grad-CAM/LIME/SHAP outputs
├── models/                     # Trained model checkpoints / architecture configs
├── scripts/                    # Utility and experiment helper scripts
├── src/                        # Core preprocessing, model, and XAI modules
├── setup.py                    # Environment and dataset setup script
├── train.py / train2.py / train3.py              # CNN training scripts (VGG16, VGG19, ResNet50V2)
├── evaluate.py / evaluate2.py / evaluate3.py     # Model evaluation & metric computation scripts
├── visualize.py / visualize2.py / visualize3.py  # Explainable AI (Grad-CAM, LIME, KernelSHAP) pipelines
├── requirements.txt            # Python dependencies
└── README.md
