# AI vs. Human Source Code Origin Detector (PFE)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Transformers](https://img.shields.io/badge/HuggingFace-CodeBERT%20%2B%20LoRA-FFD21E)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

Bachelor's Capstone Project (**PFE – Licence Sciences et Techniques, Ingénierie de Données et Développement Logiciel**, FST Al-Hoceima): an end-to-end **Data & AI pipeline** to detect whether Python source code is **human-written** or **AI-generated**.

---

## Key Highlights

- **Large-Scale Data Cleaning & Anti-Leakage Pipeline:** Processed **800,000+ Python snippets** from the **HMCorp** dataset, removing markdown wrappers/AI tags and enforcing fingerprint-based anti-leakage splits.
- **Systematic Benchmark:** Compared **Classical ML** (TF-IDF + Linear/Ensemble models), **Sequential Deep Learning**, and **Transformer** architectures across 7 progressive notebooks.
- **Parameter-Efficient Fine-Tuning:** Fine-tuned **CodeBERT** with **LoRA** (only **0.7%** trainable parameters), achieving **>92% accuracy**.
- **Explainable Streamlit App:** Interactive web interface with Python syntax validation and **signed token saliency (`gradient × input`)** highlighting which code tokens drove the prediction.

---

## Interface & Pipeline Preview

### Streamlit Application
![Streamlit Interface](assets/interface_avec_test.png)

### Data Preprocessing & Anti-Leakage Pipeline
![Preprocessing Pipeline](assets/preprocessing_pipeline_hmcorp.png)

### Model Comparison & Explainability
| Benchmark Results | Token Saliency Explainability |
| :---: | :---: |
| ![Final Scores](assets/final_scores.png) | ![Token Saliency](assets/tokens_saliency_Map.png) |

---

## Project Structure

```text
├── assets/                          # UI, pipeline, and benchmark figures
├── codebert_hmcorp_merged/          # Tokenizer & model config (place model.safetensors here)
├── docs/
│   └── PFE-IDDL-5.1.pdf             # Full Bachelor's thesis report (French)
├── notebooks/
│   ├── 01_hmcorp_exploration.ipynb
│   ├── 02_hmcorp_ml_classiques.ipynb
│   ├── 03_hmcorp_ml_finetuned_optimized.ipynb
│   ├── 04_hmcorp_dl_classiques.ipynb
│   ├── 05_hmcorp_codebert_calibrated_antileakage.ipynb
│   ├── 06_hmcorp_codebert_10k_fingerprint_split.ipynb
│   ├── 07_hmcorp_codebert_lora_vs_no_lora.ipynb
│   └── codebert_hmcorp_finetune.ipynb
├── app_hmcorp_merged.py             # Streamlit inference & explainability app
├── requirements.txt
└── .gitignore
```

---

## Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/hsnaymane/codebert-ai-code-detector.git
cd codebert-ai-code-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the merged model weights
> **Note:** `model.safetensors` (~498 MB) exceeds GitHub's 100 MB file limit and is excluded from Git.

Place your trained `model.safetensors` file inside `./codebert_hmcorp_merged/` (or run `notebooks/codebert_hmcorp_finetune.ipynb` to reproduce it).

### 4. Launch the Streamlit app
```bash
streamlit run app_hmcorp_merged.py
```

---

## Author

**Aymane El Hosni**  
- LinkedIn: [linkedin.com/in/aymane-el-hosni](https://www.linkedin.com/in/aymane-el-hosni/)
- GitHub: [github.com/hsnaymane](https://github.com/hsnaymane)
