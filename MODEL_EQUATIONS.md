# Transformer Model Architecture & Feature Engineering Equations

This document details all mathematical equations governing the feature extraction, landmark spatial normalization, and Transformer Neural Network model used in the **Medical Gesture Recognition Pipeline**.

---

## 1. MediaPipe Landmark Landmark Normalization

The landmark vector for each frame $t$ consists of 258 floating-point values extracted from MediaPipe Holistic:
- **Pose landmarks**: $33 \times 4 = 132$ features $(x, y, z, \text{visibility})$
- **Left Hand landmarks**: $21 \times 3 = 63$ features $(x, y, z)$
- **Right Hand landmarks**: $21 \times 3 = 63$ features $(x, y, z)$

$$\mathbf{x}_t = [\mathbf{p}_{t,1}, \dots, \mathbf{p}_{t,33}, \mathbf{lh}_{t,1}, \dots, \mathbf{lh}_{t,21}, \mathbf{rh}_{t,1}, \dots, \mathbf{rh}_{t,21}]^T \in \mathbb{R}^{258}$$

### 1.1 Body-Center Invariance Normalization
To make gesture features invariant to where the user stands in front of the camera, landmarks are normalized relative to the shoulder midpoint $\mathbf{c}_{\text{shoulder}}$:

$$\mathbf{c}_{\text{shoulder}} = \frac{\mathbf{p}_{t, \text{left\_shoulder}}^{(x,y,z)} + \mathbf{p}_{t, \text{right\_shoulder}}^{(x,y,z)}}{2}$$

If shoulders are not detected, the nose landmark $\mathbf{p}_{t, \text{nose}}^{(x,y,z)}$ is used as fallback center $\mathbf{c}_{\text{fallback}}$.

For all active non-zero landmark coordinates $\mathbf{v} \in \{x, y, z\}$:

$$\mathbf{v}_{\text{normalized}} = \mathbf{v}_{\text{raw}} - \mathbf{c}_{\text{center}}$$

---

## 2. Feature Embedding & Projection

Given a sequence of keypoints over $T = 30$ frames $\mathbf{X} \in \mathbb{R}^{T \times 258}$:

### 2.1 Linear Projection Layer
The 258-dimensional landmark features are projected into hidden embedding dimension $d_{\text{model}} = 64$:

$$\mathbf{H} = \mathbf{X} \mathbf{W}_p + \mathbf{b}_p, \quad \mathbf{W}_p \in \mathbb{R}^{258 \times d_{\text{model}}}, \; \mathbf{b}_p \in \mathbb{R}^{d_{\text{model}}}$$

### 2.2 Positional Embedding
To provide temporal sequence order awareness to the Transformer:

$$\mathbf{E}_{\text{pos}}(t) = \text{Embedding}(t), \quad t \in \{0, 1, \dots, T-1\}$$

$$\mathbf{Z}^{(0)} = \mathbf{H} + \mathbf{E}_{\text{pos}}$$

---

## 3. Transformer Encoder Block Equations

Each Transformer Encoder layer consists of **Multi-Head Self-Attention (MHA)** followed by a **Feed-Forward Network (FFN)** with **Layer Normalization** and **Residual Connections**.

### 3.1 Scaled Dot-Product Self-Attention
For queries $\mathbf{Q}$, keys $\mathbf{K}$, and values $\mathbf{V}$ derived from input representations $\mathbf{Z} \in \mathbb{R}^{T \times d_{\text{model}}}$:

$$\mathbf{Q} = \mathbf{Z} \mathbf{W}^Q, \quad \mathbf{K} = \mathbf{Z} \mathbf{W}^K, \quad \mathbf{V} = \mathbf{Z} \mathbf{W}^V$$

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_k}} \right) \mathbf{V}$$

where $d_k = \frac{d_{\text{model}}}{h}$ is the dimension per head (for $h=4$ heads, $d_k = 16$).

### 3.2 Multi-Head Attention (MHA)
Concatenates outputs from $h$ parallel attention heads:

$$\text{head}_i = \text{Attention}(\mathbf{Z} \mathbf{W}_i^Q, \mathbf{Z} \mathbf{W}_i^K, \mathbf{Z} \mathbf{Z}_i^V)$$

$$\text{MHA}(\mathbf{Z}) = \text{Concat}(\text{head}_1, \text{head}_2, \dots, \text{head}_h) \mathbf{W}^O$$

### 3.3 Layer Normalization (LayerNorm)
Normalizes features across hidden dimensions for batch stability:

$$\text{LN}(\mathbf{z}) = \frac{\mathbf{z} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}$$

where $\mu = \frac{1}{d} \sum_{i=1}^d z_i$ and $\sigma^2 = \frac{1}{d} \sum_{i=1}^d (z_i - \mu)^2$.

### 3.4 Encoder Residual Block 1
$$\mathbf{Z}^{(1)'} = \text{LN}\Big( \mathbf{Z}^{(0)} + \text{Dropout}\big(\text{MHA}(\mathbf{Z}^{(0)})\big) \Big)$$

$$\text{FFN}(\mathbf{x}) = \text{Dropout}\Big( \text{ReLU}\big(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1\big) \Big) \mathbf{W}_2 + \mathbf{b}_2$$

$$\mathbf{Z}^{(1)} = \text{LN}\Big( \mathbf{Z}^{(1)'} + \text{Dropout}\big(\text{FFN}(\mathbf{Z}^{(1)'})\big) \Big)$$

---

## 4. Dual Global Pooling & Classification Head

To collapse the temporal sequence dimension $T$ into a single feature representation for classification:

### 4.1 Dual Pooling (Global Average + Global Max)
$$\mathbf{g}_{\text{avg}} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{Z}_t^{(2)} \in \mathbb{R}^{d_{\text{model}}}$$

$$\mathbf{g}_{\text{max}} = \max_{1 \le t \le T} \mathbf{Z}_t^{(2)} \in \mathbb{R}^{d_{\text{model}}}$$

$$\mathbf{u} = \text{Concat}(\mathbf{g}_{\text{avg}}, \mathbf{g}_{\text{max}}) \in \mathbb{R}^{2 \cdot d_{\text{model}}}$$

### 4.2 Dense Classification Layers
$$\mathbf{h}_1 = \text{Dropout}_{0.3}\Big( \text{ReLU}(\mathbf{u} \mathbf{W}_{c1} + \mathbf{b}_{c1}) \Big), \quad \mathbf{W}_{c1} \in \mathbb{R}^{128 \times 128}$$

$$\mathbf{h}_2 = \text{Dropout}_{0.2}\Big( \text{ReLU}(\mathbf{h}_1 \mathbf{W}_{c2} + \mathbf{b}_{c2}) \Big), \quad \mathbf{W}_{c2} \in \mathbb{R}^{128 \times 64}$$

### 4.3 Softmax Output Probabilities
$$\mathbf{z}_{\text{logits}} = \mathbf{h}_2 \mathbf{W}_{\text{out}} + \mathbf{b}_{\text{out}}, \quad \mathbf{W}_{\text{out}} \in \mathbb{R}^{64 \times 21}$$

$$P(Y = c \mid \mathbf{X}) = \text{Softmax}(\mathbf{z}_{\text{logits}})_c = \frac{e^{z_c}}{\sum_{j=1}^{21} e^{z_j}}$$
