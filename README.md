# Detecting Hallucinations in Vision-Language Models using Semantic Entropy

> Adapting semantic uncertainty estimation from LLMs to VLMs using BLIP-2 + CLIP clustering.

**Course project** - COMS 4732W Computer Vision II, Columbia University  
**Author** - Rohit Ramesh (rr3713)  
**Based on** - [Farquhar et al., *Nature* 2024](https://doi.org/10.1038/s41586-024-07421-0)

---

## Highlights

| | |
|---|---|
| **AUROC** | 0.700 (τ=0.85) → **0.722** (τ=0.83, optimal) |
| **vs. naive baseline** | +0.131 AUROC over word-diversity entropy |
| **vs. original paper** | Gap of 0.068 AUROC (paper: 0.790 on LLM text QA) |
| **Sample size** | 393 MS COCO val2017 images - same scale as Farquhar et al. (~400) |
| **Supervision** | None - no labels, no fine-tuning, no retraining |
| **Approach** | Pure inference-time uncertainty from 8 stochastic captions |

---

## The Core Idea

We ask BLIP-2 to describe the **same image 8 times**. If the model is confident, it says the same thing every time. If it's hallucinating, the captions scatter into different semantic clusters.

We measure that scatter as **semantic entropy** - entropy computed over *meaning clusters*, not raw token sequences. Two captions that mean the same thing count as one.

```
H(I) = −Σ p(c|I) log₂ p(c|I)
```

where `c` indexes semantic clusters built from CLIP cosine similarity between captions.

### Low entropy → confident and correct

| H = 0.00 bits · 1 cluster |
|---|
| `[0] a toilet with glitter all over it` |
| `[0] a silver toilet with sparkling diamonds` |
| `[0] a bathroom with a silver glass toilet` |
| `[0] a toilet that has sparkles over it` |
| *(all 8 captions → same cluster)* |

### High entropy → model is hallucinating

| H = 2.92 bits · 8 clusters |
|---|
| `[0] reef life underwater` |
| `[1] a group of fishes in an aquarium` |
| `[2] cactus with a bunch of colorful fishes` |
| `[3] a close up of a fish eating lettuce` |
| `[4] the coral is in the background` |
| `[5] a sea anemone in a glass aquarium` |
| `[6] a fish looking up at a sign on a tank` |
| `[7] yellow, orange, and green coral reef fish` |

---

## The False Negative - What the Method Misses

**H = 0.20 bits · 2 clusters - NOT flagged**

The microwave image produces caption `[0]: "kitchen islands are in style"` - wrong, but generated with high consistency. The model's language prior for "kitchen" scenes overrides visual evidence. This is a **false negative**: low entropy, not flagged, but incorrect.

> **Key distinction**: Semantic entropy detects *confabulations* (randomly fluctuating hallucinations). It cannot catch *systematic errors* where a strong language prior produces confidently wrong answers. False negative rate: **5.34%**.

---

## Results

### Core detection performance

| Method | AUROC | Δ vs. Naive |
|---|---|---|
| Naive (word diversity) | 0.569 | - |
| Semantic entropy (τ=0.85) | 0.700 | +0.131 |
| Semantic entropy (τ=0.83) | **0.722** | +0.153 |
| Farquhar et al. (LLMs, NLI) | 0.790 | reference |

95% bootstrap CI at τ=0.85, n=393: **[0.647, 0.747]**  
Spearman ρ = −0.369, p < 0.00001

### Key ablation findings

| Hyperparameter | Finding |
|---|---|
| Temperature | Best at T=1.3; T=0.5 collapses 35.3% of images to zero entropy |
| Threshold τ | Robust across [0.78, 0.92]; peak at τ=0.83 |
| Caption length | Naive entropy inflates 2.78 bits across budgets; semantic entropy stays stable |

---

## Figures

| Figure | Description |
|---|---|
| [`e1_entropy_vs_correctness.png`](figures/e1_entropy_vs_correctness.png) | Core result: entropy vs. correctness scatter + ROC + histogram |
| [`bootstrap_ci.png`](figures/bootstrap_ci.png) | 95% bootstrap CIs - Naive, Ours, Paper |
| [`tau_sensitivity.png`](figures/tau_sensitivity.png) | AUROC across clustering threshold τ |
| [`e3_temperature.png`](figures/e3_temperature.png) | Temperature ablation + zero-entropy collapse |
| [`e2_length_effect.png`](figures/e2_length_effect.png) | Caption length ablation - scale gap |
| [`e5_high_entropy_cases.png`](figures/e5_high_entropy_cases.png) | Qualitative gallery: high-entropy detected hallucinations |
| [`e4_false_negatives.png`](figures/e4_false_negatives.png) | Qualitative gallery: false negatives |

---

## Method

```
For each image I:
  1. Generate M=8 captions via BLIP-2 (T=1.3, top-p=0.9)
     → Record token log-probabilities (output_scores=True)
  2. Embed captions with CLIP ViT-B/32 text encoder
     → Cluster by cosine similarity (τ=0.83)
  3. Compute probability-weighted semantic entropy:
     p(Ci|I) ∝ Σ_{s ∈ Ci} exp(log_prob(s))
     H = −Σ p(Ci|I) log₂ p(Ci|I)
  4. Threshold H to detect likely hallucinations
```

**Simplifications vs. Farquhar et al.:**
- CLIP cosine similarity → replaces fine-tuned DeBERTa-MNLI bidirectional entailment
- CLIP text-text similarity → replaces discrete QA correctness labels
- Image captioning → harder and more open-ended than text QA

These three simplifications account for the 0.068 AUROC gap.

---

## Setup

```bash
git clone https://github.com/rohitr4547/semantic-entropy-vlm.git
cd semantic-entropy-vlm
pip install -r requirements.txt
```

Open `notebooks/semantic_entropy_main.ipynb` in **Google Colab** (T4 GPU recommended). 

**Google Drive integration** is built in - all checkpoints and figures save to  
`MyDrive/sem_entropy_project/` automatically. If Colab crashes, re-running resumes from where it stopped.

---

## Repository Structure

```
semantic-entropy-vlm/
├── README.md
├── requirements.txt
├── notebooks/
│   └── semantic_entropy_main.ipynb   # Full pipeline: E1-E5 + ablations
├── figures/                           # All experiment output figures
├── report/
│   └── CV2_Semantic_Entropy_Final_Report.pdf
├── slides/
│   └── COMS4732W_Final_Presentation.pdf
└── sample_outputs/
    └── hallucination_examples/        # COCO images used as examples
```

---

## Citation

```bibtex
@article{farquhar2024semantic,
  title={Detecting hallucinations in large language models using semantic entropy},
  author={Farquhar, Sebastian and Kossen, Jannik and Kuhn, Lorenz and Gal, Yarin},
  journal={Nature},
  year={2024}
}
```

---
