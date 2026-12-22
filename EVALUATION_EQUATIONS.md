# Evaluation Metrics & Mathematical Equations

This document contains the complete mathematical definitions and formulas used to evaluate the **Medical Gesture Recognition Model**.

---

## 1. Primary Classification Contingency Matrix (Confusion Matrix)

For a multi-class classification problem with $C = 21$ classes, the predictions for class $c \in \{1, 2, \dots, C\}$ are evaluated against true labels using four basic binary outcomes:

- **True Positives ($\text{TP}_c$)**: Samples correctly predicted as class $c$.
- **False Positives ($\text{FP}_c$)**: Samples incorrectly predicted as class $c$ when they belong to another class $k \ne c$.
- **True Negatives ($\text{TN}_c$)**: Samples correctly predicted as not belonging to class $c$.
- **False Negatives ($\text{FN}_c$)**: Samples belonging to class $c$ that were incorrectly predicted as class $k \ne c$.

$$\text{TP}_c = \mathbf{C}_{c,c}$$

$$\text{FP}_c = \sum_{k \ne c} \mathbf{C}_{k,c}$$

$$\text{FN}_c = \sum_{k \ne c} \mathbf{C}_{c,k}$$

$$\text{TN}_c = \sum_{i \ne c} \sum_{j \ne c} \mathbf{C}_{i,j}$$

where $\mathbf{C} \in \mathbb{R}^{C \times C}$ represents the raw Confusion Matrix, $\mathbf{C}_{i,j}$ being the number of samples with true class $i$ predicted as class $j$.

---

## 2. Classification Accuracy

### 2.1 Overall Accuracy
Overall accuracy measures the total fraction of correct predictions across all classes over the total dataset size $N$:

$$\text{Accuracy} = \frac{\sum_{c=1}^{C} \text{TP}_c}{N} = \frac{\text{Tr}(\mathbf{C})}{\sum_{i=1}^{C} \sum_{j=1}^{C} \mathbf{C}_{i,j}}$$

### 2.2 Per-Class Accuracy
The recognition accuracy for an individual gesture/symptom class $c$:

$$\text{Accuracy}_c = \frac{\text{TP}_c + \text{TN}_c}{\text{TP}_c + \text{TN}_c + \text{FP}_c + \text{FN}_c}$$

---

## 3. Precision (Positive Predictive Value)

Precision measures the fraction of true positive gesture detections among all positive predictions for class $c$:

$$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$$

If $\text{TP}_c + \text{FP}_c = 0$, then $\text{Precision}_c = 0$.

---

## 4. Recall (Sensitivity / True Positive Rate)

Recall (or Sensitivity / True Positive Rate - TPR) measures the ability of the model to detect all true occurrences of symptom gesture $c$:

$$\text{Recall}_c = \text{Sensitivity}_c = \text{TPR}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$$

---

## 5. Specificity & False Positive Rate

### 5.1 Specificity (True Negative Rate)
Specificity measures the proportion of actual negative instances that are correctly identified as negative:

$$\text{Specificity}_c = \text{TNR}_c = \frac{\text{TN}_c}{\text{TN}_c + \text{FP}_c}$$

### 5.2 False Positive Rate (FPR)
The proportion of negative instances incorrectly classified as positive:

$$\text{FPR}_c = \frac{\text{FP}_c}{\text{FP}_c + \text{TN}_c} = 1 - \text{Specificity}_c$$

---

## 6. F1-Score & $F_\beta$-Score

### 6.1 Standard $F_1$-Score
The harmonic mean of Precision and Recall for class $c$, balancing false positives and false negatives:

$$F_{1, c} = 2 \cdot \frac{\text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c} = \frac{2 \cdot \text{TP}_c}{2 \cdot \text{TP}_c + \text{FP}_c + \text{FN}_c}$$

### 6.2 General $F_\beta$-Score
Allows weighting precision vs recall via hyperparameter $\beta$:

$$F_{\beta, c} = (1 + \beta^2) \cdot \frac{\text{Precision}_c \cdot \text{Recall}_c}{(\beta^2 \cdot \text{Precision}_c) + \text{Recall}_c}$$

---

## 7. Averaging Strategies for Multi-Class Evaluation

### 7.1 Macro-Averaging
Calculates metrics independently for each class $c$ and computes the unweighted arithmetic mean (treats all classes equally):

$$\text{Macro Precision} = \frac{1}{C} \sum_{c=1}^{C} \text{Precision}_c$$

$$\text{Macro Recall} = \frac{1}{C} \sum_{c=1}^{C} \text{Recall}_c$$

$$\text{Macro } F_1 = \frac{1}{C} \sum_{c=1}^{C} F_{1, c}$$

### 7.2 Micro-Averaging
Aggregates global counts of $\text{TP}$, $\text{FP}$, and $\text{FN}$ across all classes before computing metrics (dominated by majority classes):

$$\text{Micro Precision} = \frac{\sum_{c=1}^{C} \text{TP}_c}{\sum_{c=1}^{C} (\text{TP}_c + \text{FP}_c)}$$

$$\text{Micro Recall} = \frac{\sum_{c=1}^{C} \text{TP}_c}{\sum_{c=1}^{C} (\text{TP}_c + \text{FN}_c)}$$

$$\text{Micro } F_1 = 2 \cdot \frac{\text{Micro Precision} \cdot \text{Micro Recall}}{\text{Micro Precision} + \text{Micro Recall}}$$

### 7.3 Weighted-Averaging
Weights the metric of each class by its support $S_c$ (number of true instances of class $c$):

$$\text{Weighted } F_1 = \sum_{c=1}^{C} \left( \frac{S_c}{N} \right) F_{1, c}$$

where $S_c = \text{TP}_c + \text{FN}_c$ and $N = \sum_{c=1}^C S_c$.

---

## 8. ROC Curve & Area Under Curve (AUC-ROC)

The Receiver Operating Characteristic (ROC) curve plots $\text{TPR}_c(t)$ against $\text{FPR}_c(t)$ across varying decision threshold values $t \in [0, 1]$:

$$\text{TPR}_c(t) = \frac{\text{TP}_c(t)}{\text{TP}_c(t) + \text{FN}_c(t)}, \quad \text{FPR}_c(t) = \frac{\text{FP}_c(t)}{\text{FP}_c(t) + \text{TN}_c(t)}$$

The Area Under the ROC Curve ($\text{AUC}_c$) is computed by integrating the ROC function:

$$\text{AUC}_c = \int_{0}^{1} \text{TPR}_c(\text{FPR}_c) \, d(\text{FPR}_c)$$

---

## 9. Precision-Recall Curve & Average Precision (AP)

The Precision-Recall curve plots $\text{Precision}_c(t)$ vs $\text{Recall}_c(t)$ for thresholds $t$. The Average Precision ($\text{AP}_c$) summarizes the curve as a weighted mean of precisions achieved at each threshold:

$$\text{AP}_c = \sum_{k=1}^{K} (R_k - R_{k-1}) P_k$$

where $P_k$ and $R_k$ are the precision and recall at the $k$-th threshold.

---

## 10. Loss Functions

### 10.1 Categorical Cross-Entropy Loss
For one-hot target vector $\mathbf{y}_i \in \{0, 1\}^C$ and predicted probability output $\hat{\mathbf{y}}_i \in [0, 1]^C$:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \log(\hat{y}_{i,c})$$

### 10.2 Sparse Categorical Cross-Entropy Loss
For integer label $y_i \in \{0, 1, \dots, C-1\}$:

$$\mathcal{L}_{\text{SCCE}} = -\frac{1}{N} \sum_{i=1}^{N} \log(\hat{y}_{i, y_i})$$

---

## 11. Feature Pre-processing & Normalization Equations

### 11.1 Landmark Z-Score Normalization (StandardScaler)
For feature value $x_{i,f}$ of frame landmark dimension $f \in \{1, \dots, 258\}$:

$$\mu_f = \frac{1}{M} \sum_{i=1}^{M} x_{i,f}, \quad \sigma_f = \sqrt{\frac{1}{M} \sum_{i=1}^{M} (x_{i,f} - \mu_f)^2 + \epsilon}$$

$$\hat{x}_{i,f} = \frac{x_{i,f} - \mu_f}{\sigma_f}$$
