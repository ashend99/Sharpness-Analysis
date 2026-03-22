# 🧠 Loss Landscape Flatness and Model Merge Compatibility in Vision Transformers

## 📌 Overview

This project investigates whether **loss landscape geometry** influences the effectiveness of **model merging** in Vision Transformers. Specifically, we compare models trained with standard optimization (Adam) and **Sharpness-Aware Minimization (SAM)** to evaluate how flatness impacts interpolation performance.

---

## 🎯 Research Question

> Do models trained in flatter regions of the loss landscape retain higher accuracy when merged?

---

## 🏗️ Experimental Setup

* **Model:** DeiT-Tiny (Vision Transformer)
* **Dataset:** STL-10
* **Training:** Fine-tuning from pretrained weights
* **Optimizers:**

  * Adam (baseline)
  * SAM (flatness-aware)

### Models Trained

| Model | Optimizer | Seed |
| ----- | --------- | ---- |
| A1    | Adam      | 0    |
| A2    | Adam      | 42   |
| S1    | SAM       | 0    |
| S2    | SAM       | 42   |

---

## 🔗 Model Merging

We evaluate merge compatibility via **weight interpolation**:

[
\theta_{merge} = \alpha \theta_1 + (1-\alpha)\theta_2
]

where α ∈ [0, 1].

---

## 📊 Results

### 🔹 Merge Performance

* **Adam models:** Improve when merged, but less stable
* **SAM models:** Achieve higher accuracy and smoother interpolation

| Metric            | Adam Pair | SAM Pair  |
| ----------------- | --------- | --------- |
| Best Single Model | ~0.90     | ~0.925    |
| Merged (α = 0.5)  | **0.936** | **0.942** |
| Gain from Merge   | +3.6%     | +1.7%     |

---

### 🔹 Loss Landscape Sharpness

| Model | Sharpness |
| ----- | --------- |
| A1    | 0.647     |
| A2    | 0.556     |
| S1    | 0.352     |
| S2    | 0.389     |

> SAM-trained models exhibit significantly **lower sharpness**, confirming flatter minima.

---

## 🔬 Key Insight 1: Flatness Improves Merge Compatibility

SAM-trained models, which converge to **flatter minima**, show more stable and higher-performing interpolation behavior. This supports the hypothesis that:

> Flat regions of the loss landscape enable interpolation paths that remain in low-loss regions.

---

## 🔬 Key Insight 2: Merging Can Improve Performance

Interestingly, interpolation between models can **outperform individual models**, acting as a form of implicit regularization.

---

## 🔬 Key Insight 3: Layer-wise Domain Sensitivity

We analyze activations of the merged SAM model by grouping STL-10 classes into:

* **Animals:** bird, cat, deer, dog, horse, monkey
* **Vehicles:** airplane, car, ship, truck

### Observed Pattern

* **Early layers (0–4):** Near-zero difference → shared representations
* **Middle layers (5–8):** Small divergence → emerging specialization
* **Late layers (9–11):** Strong divergence → domain-specific features

Example (Animals − Vehicles activation difference):

```
[-0.003, 0.008, 0.012, ..., -0.26, -0.51]
```

---

## 🔥 Key Insight

> Domain-specific behavior emerges primarily in deeper transformer layers, while early layers remain shared.

---

## 🧠 Implication for Model Merging

These findings suggest that:

* Uniform merging is suboptimal in multi-domain settings
* Domain-specific information is localized in deeper layers

---

## 🚀 Connection to Research Direction

This project motivates a framework for:

> **Selective Inference-Time Model Merging**

Where:

* Shared layers are preserved
* Domain-specific layers are selectively activated or masked
