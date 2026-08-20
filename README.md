<h1 align="center">
  CRAFT: Contextual Residual Adaptive Feature Transport
</h1>

<div align="center">

<p><em>A flow-inspired, transport-before-interaction framework for unified recommendation.</em></p>

[![Paper](https://img.shields.io/badge/Paper-CRAFT-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](#-citation)
[![Model](https://img.shields.io/badge/Model-Source_Code-2F80ED?style=for-the-badge&logo=pytorch&logoColor=white)](craft_model.py)
[![Best AUC](https://img.shields.io/badge/Best_Test_AUC-0.838192-00A67E?style=for-the-badge)](#-performance)
[![Competition](https://img.shields.io/badge/TAAC2026-UniRec-7B61FF?style=for-the-badge)](https://algo.qq.com/)

</div>

![CRAFT architecture](assets/craft_architecture.png)

**CRAFT** reframes unified recommendation from local feature interaction to controlled representation transport. Non-sequential context actively generates layer-wise displacement and memory-preserving signals for intent and sequence states before bridge-based information exchange.

> [!NOTE]
> This is a **model-only research release**. It contains the complete CRAFT architecture without private data, preprocessing, training pipelines, teacher models, checkpoints, or platform-specific engineering.

---

## 🔥 News

- **[2026-08-20] Model-only release.** We release the paper-aligned CRAFT implementation and architecture documentation.
- **[Post-submission] New best result.** A step-aligned `CRAFT-D480-2L` run reaches **0.838192** test AUC, our best observed score.
- **[Paper result] Depth scaling.** CRAFT remains effective at six stacked blocks and reaches **0.838148** test AUC.

---

## 📋 Table of Contents

- [✨ Highlights](#-highlights)
- [💡 Motivation](#-motivation)
- [🧠 Method](#-method)
- [🏆 Performance](#-performance)
- [📦 Model Release](#-model-release)
- [⬇️ Installation](#️-installation)
- [🚀 Quick Start](#-quick-start)
- [📖 Citation](#-citation)

---

## ✨ Highlights

🌊 **Transport-before-interaction** — CRAFT controls how representations move across depth before performing information exchange.

🎯 **Intent-centered unification** — Intent tokens form a compact interface between global multi-field context and dynamic behavior sequences.

🛡️ **Reliability-aware control** — Non-sequential fields are softly weighted before generating sample-conditioned transport parameters.

🧱 **Stackable unified block** — The same CRAFT block supports depth and width expansion without introducing separate feature and sequence towers.

📈 **Strong empirical performance** — CRAFT improves the controlled interaction model with and without distillation and reaches a post-submission best AUC of **0.838192**.

---

## 💡 Motivation

Unified recommendation models commonly ask:

> **How should heterogeneous features interact?**

CRAFT asks an additional question:

> **How should contextual information be filtered, transported, and preserved while representations evolve across stacked blocks?**

Directly repeating interaction layers can overwrite useful intent evidence, amplify unreliable fields, or compress heterogeneous states into increasingly similar representations. CRAFT addresses this transport bottleneck by changing the role of non-sequential features from passive interaction targets to active controllers of representation evolution.

---

## 🧠 Method

CRAFT maintains three state groups at layer $l$:

- intent tokens $\{I_m^{(l)}\}_{m=1}^{M}$;
- non-sequential context tokens $N^{(l)}$;
- multi-domain sequence tokens $\{S_m^{(l)}\}_{m=1}^{M}$.

Each block follows a two-stage decomposition:

$$
\widetilde{X}^{(l)}=\mathcal{T}^{(l)}\!\left(X^{(l)}\right),
\qquad
X^{(l+1)}=\mathcal{B}^{(l)}\!\left(\widetilde{X}^{(l)}\right).
$$

### Contextual Residual Feature Transport

The transport operator $\mathcal{T}$ summarizes non-sequential fields through reliability-weighted pooling. The resulting contextual field generates adaptive scaling, bias, and bounded memory signals for intent and sequence states.

This produces a **sample-conditioned residual displacement** while retaining a controlled path to the initial representation. Zero-initialized modulation makes each transport path start close to identity, improving optimization stability.

### CRAFT Bridge

The bridge operator $\mathcal{B}$ performs three complementary updates:

1. sequence refinement with a lightweight domain-specific encoder;
2. intent-to-sequence retrieval through cross-attention;
3. joint intent-field mixing through token-subspace rewiring and channel mixing.

The resulting block is implemented directly as:

```text
CRAFTBlock
├── ContextualResidualFeatureTransport
└── CRAFTBridge
```

> [!IMPORTANT]
> CRAFT is **inspired by the displacement-field perspective of flow matching**, but it is not a generative flow-matching model. It uses no ODE solver, stochastic path, or flow-matching objective.

---

## 🏆 Performance

### Main Results

| Model | Test AUC | Params | GFLOPs |
| --- | ---: | ---: | ---: |
| Optimized Interaction Model | 0.837165 | 307.27M | 6.955 |
| **CRAFT** | **0.837231** | 308.69M | 6.970 |
| Interaction Model + Distillation | 0.837983 | 334.87M | 9.889 |
| **CRAFT + Distillation** | **0.838090** | 308.69M | 6.970 |
| **CRAFT-6L** | **0.838148** | 352.56M | 19.013 |
| **CRAFT-D480-2L (post-submission)** | **0.838192** | 328.46M | 8.944* |

`*` The D480 GFLOPs value is estimated from profiled D420 and D600 two-block configurations and should be re-profiled before being treated as a final efficiency measurement.

CRAFT improves over the interaction-only counterpart both with and without distillation. The post-submission D480 result was obtained after the paper submission and is not part of the submitted paper's primary claims.

### Scaling Exploration

![CRAFT scaling](assets/craft_scaling.png)

Depth scaling improves the two-block result from `0.838090` to `0.838148` at six blocks. Width scaling reveals a capacity sweet spot at `d_model=480`, rather than a simple “larger is always better” trend.

Representation diagnostics further show that additional CRAFT blocks primarily expand the effective rank of intent carriers. This supports the view that depth adds capacity to the interface transporting contextual and sequential evidence instead of uniformly inflating every hidden space.

---

## 📦 Model Release

```text
CRAFT/
├── assets/
│   ├── craft_architecture.png
│   └── craft_scaling.png
├── craft_model.py
├── README.md
├── requirements.txt
└── .gitignore
```

The release includes:

- ✅ complete CRAFT model definition;
- ✅ paper-aligned module names and architecture;
- ✅ heterogeneous tokenization and multi-domain sequence modeling;
- ✅ CPU/GPU-compatible PyTorch modules;
- ✅ architecture and scaling visualizations.

The release does not include:

- ❌ private data, schemas, or feature statistics;
- ❌ preprocessing and feature-engineering pipelines;
- ❌ training, distillation, or platform submission code;
- ❌ checkpoints, logs, or internal experiment configurations.

---

## ⬇️ Installation

```bash
git clone https://github.com/YOUR_NAME/CRAFT.git
cd CRAFT
python -m pip install -r requirements.txt
```

Requirements:

- Python 3.10+
- PyTorch 2.1+

---

## 🚀 Quick Start

```python
from craft_model import CRAFTBlock, CRAFTModel, ModelInput
```

`CRAFTModel` expects dataset-specific feature specifications and a `ModelInput` containing sparse fields, dense fields, multi-domain behavior sequences, temporal signals, and sample context. These inputs should be constructed by an external preprocessing pipeline.

For inference, call `model.eval()` before `model.predict(...)` to disable dropout and use BatchNorm running statistics consistently.

---

## 📖 Citation

If you find CRAFT useful, please cite:

> **From Feature Interaction to Feature Transport: A Unified Block for Scalable Recommendation Models.**

BibTeX metadata will be added after the public paper release.

---

## License

No license is granted by default. Add a license approved by all code owners before publishing the repository.
