"""
app_hmcorp.py — Streamlit interface for CodeBERT AI-vs-Human classifier
Fine-tuned on HMCorp dataset. Python-only input.

Usage:
    pip install streamlit transformers torch pandas
    streamlit run app_hmcorp.py

Set MODEL_PATH to the folder you downloaded from Kaggle (merged model).
"""

import re
import torch
import numpy as np
import pandas as pd
import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_PATH = "./codebert_hmcorp_merged"   # ← change to your local path
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

MARKDOWN_LANG_RE = re.compile(r'^(python|java|javascript|cpp|c\+\+|c#|go|rust|typescript)\s*\n', re.I)
PYTHON_SYNTAX_RE = re.compile(
    r'^\s*(def |class |import |from |@|if __name__|async def |'
    r'lambda |yield |return |raise |with |assert |pass\b|break\b|continue\b|'
    r'elif |else:|try:|except |finally:)',
    re.MULTILINE
)

# ── Load model (cached) ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_model(path: str):
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(
            f"Dossier introuvable.\n"
            f"Chemin analysé : {p}\n"
            f"Vérifiez que le dossier existe à cet emplacement."
        )
    resolved_path = str(p)
    tok   = AutoTokenizer.from_pretrained(resolved_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(resolved_path, local_files_only=True)
    model.eval().to(DEVICE)
    return tok, model

# ── Preprocessing ──────────────────────────────────────────────────────────
def clean_code(code: str, char_truncate: int) -> str:
    code = MARKDOWN_LANG_RE.sub("", code)
    # Supprime le tag AI-generated s'il est présent
    code = re.sub(r'\s*#\s*AI-generated\s*$', '', code, flags=re.IGNORECASE | re.MULTILINE)
    code = code[:char_truncate]
    return code.strip()

def is_python_code(text: str) -> bool:
    """Vérifie si le texte contient de la syntaxe Python reconnaissable."""
    return bool(PYTHON_SYNTAX_RE.search(text))

# ── Saliency signée (gradient × input) ────────────────────────────────────
def get_token_saliency_signed(model, tokenizer, input_ids, attention_mask, pred_class: int):
    """
    Retourne les scores de saliency par token (gradient × embedding).
    - Score brut signé : positif → pousse vers AI, négatif → pousse vers Human
    - Score normalisé [0,1] pour la colorisation
    """
    model.eval()
    embed = model.roberta.embeddings.word_embeddings
    ids_tensor  = torch.tensor([input_ids]).to(DEVICE)
    mask_tensor = torch.tensor([attention_mask]).to(DEVICE)

    emb = embed(ids_tensor)
    emb.retain_grad()

    logits = model(inputs_embeds=emb, attention_mask=mask_tensor).logits

    # Score = logit(AI) − logit(Human) → valeur positive = penche vers AI
    score = logits[0, 1] - logits[0, 0]
    model.zero_grad()
    score.backward()

    grad    = emb.grad[0].detach().cpu().numpy()      # (seq_len, hidden)
    emb_np  = emb[0].detach().cpu().numpy()
    signed  = (grad * emb_np).sum(axis=-1)            # score signé par token
    absval  = np.abs(signed)
    normed  = (absval - absval.min()) / (absval.max() - absval.min() + 1e-8)
    return signed, normed

def get_top_token_importance(model, tokenizer, input_ids, attention_mask, top_n: int = 15):
    """Retourne les top_n tokens les plus influents avec leur score signé."""
    signed, _ = get_token_saliency_signed(model, tokenizer, input_ids, attention_mask, pred_class=1)
    tokens     = tokenizer.convert_ids_to_tokens(input_ids)
    attn       = attention_mask

    real_indices = [
        i for i, (tok, att) in enumerate(zip(tokens, attn))
        if att == 1 and tok not in ['<s>', '</s>', '<pad>', '<unk>']
    ]
    token_scores = [(tokens[i], float(signed[i])) for i in real_indices]
    token_scores.sort(key=lambda x: abs(x[1]), reverse=True)
    return token_scores[:top_n]

# ── Colorisation des tokens ────────────────────────────────────────────────
def colorize_tokens(tokens: list, signed: np.ndarray, normed: np.ndarray) -> str:
    """HTML avec tokens colorés : rouge = signal AI, bleu = signal Human."""
    parts = []
    for tok, s, n in zip(tokens, signed, normed):
        display = tok.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
        if s > 0:
            r, g, b = int(220 * n + 240 * (1 - n)), int(50 * n + 240 * (1 - n)), int(50 * n + 240 * (1 - n))
        else:
            r, g, b = int(50 * n + 240 * (1 - n)), int(100 * n + 240 * (1 - n)), int(220 * n + 240 * (1 - n))
        style = (
            f"background-color:rgb({r},{g},{b});"
            f"color:{'white' if n > 0.5 else '#222'};"
            "padding:1px 3px; border-radius:3px; margin:1px;"
            "font-family:monospace; font-size:13px;"
        )
        parts.append(f'<span style="{style}">{display}</span>')
    return "".join(parts)

# ── Gestion d'état de l'éditeur de code ────────────────────────────────────
# Le widget text_area doit avoir une clé explicite pour pouvoir être vidé/
# rempli depuis du code Python. Toutes les modifications de cette clé se
# font via des callbacks `on_click`, qui s'exécutent AVANT que le widget ne
# soit recréé au prochain run (sinon Streamlit lève une exception : on ne
# peut pas modifier st.session_state[key] après que le widget avec cette
# clé a déjà été instancié dans le run courant).
CODE_KEY = "code_text"

def clear_code():
    """Callback du bouton Clear : vide l'éditeur et efface l'analyse précédente."""
    st.session_state[CODE_KEY] = ""
    st.session_state.pop("_last_inference", None)
    st.session_state.pop("_last_uploaded_name", None)

def load_demo(code: str):
    """Callback des boutons de démo : injecte un exemple et déclenche l'analyse auto."""
    st.session_state[CODE_KEY] = code
    st.session_state["auto_analyze"] = True
    st.session_state.pop("_last_inference", None)

# ── Interface Streamlit ────────────────────────────────────────────────────
st.set_page_config(page_title="AI vs Human Code Detector", page_icon="🔍", layout="wide")

st.title("🔍 AI vs Human Code Classifier")
st.caption(f"Model: **CodeBERT** fine-tuned on HMCorp · Device: `{DEVICE}` · **Python only**")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    model_path_input = st.text_input("Model path", value=MODEL_PATH)

    threshold = st.slider(
        "Decision threshold (→ AI)",
        min_value=0.30, max_value=0.90, value=0.50, step=0.01,
        help="Probability above this → predicted AI-generated. "
             "Increase if the model over-predicts AI (reduces false positives)."
    )

    show_saliency = st.checkbox("Show token saliency map", value=True)
    show_explain  = st.checkbox("Show top influential tokens table", value=True)
    top_n = st.slider("Number of tokens to analyse", 5, 30, 15,
                      help="Top N tokens by absolute gradient score")

    st.divider()
    st.markdown("**Label convention**")
    st.markdown("🟢 `Human` — code written by a developer")
    st.markdown("🔴 `AI` — code generated by an LLM")

# ── Load model ─────────────────────────────────────────────────────────────
try:
    tokenizer, model = load_model(model_path_input)
    cfg           = model.config
    char_truncate = getattr(cfg, "inference_char_truncate", 545)
    max_length    = getattr(cfg, "inference_max_length",    512)
    id2label      = cfg.id2label   # {0: "Human", 1: "AI"}
except Exception as e:
    st.error(f"❌ Could not load model from `{model_path_input}`\n\n{e}")
    st.info("Make sure you unzipped the Kaggle output and set the correct path in the sidebar.")
    st.stop()

# ── Diagnostics biais (sidebar, après chargement du modèle) ───────────────
with st.sidebar:
    st.divider()
    st.subheader("🔬 Model Bias Diagnostic")
    try:
        with torch.no_grad():
            bias = model.classifier.out_proj.bias.cpu().numpy()
        st.metric("Bias Human (logit 0)", f"{bias[0]:.4f}")
        st.metric("Bias AI    (logit 1)", f"{bias[1]:.4f}")
        if bias[1] > bias[0]:
            diff = bias[1] - bias[0]
            st.warning(
                f"⚠️ Natural bias toward **AI** of +{diff:.3f}. "
                f"Recommended threshold: **{0.5 + diff/4:.2f}**"
            )
        else:
            st.success("✅ No significant bias detected.")
    except Exception:
        st.info("Bias diagnostic not available for this model.")

    st.divider()
    st.subheader("🧪 Quick tests")
    if st.button("Test: simple human code"):
        try:
            enc = tokenizer(
                "a, b = map(int, input().split())\nprint(a+b)",
                return_tensors="pt", truncation=True,
                padding="max_length", max_length=max_length
            ).to(DEVICE)
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits, dim=-1)[0].cpu().numpy()
            label = id2label[1 if p[1] >= threshold else 0]
            icon  = "🔴" if label.lower() == "ai" else "🟢"
            st.write(f"{icon} **{label}** | P(ai)={p[1]:.3f}")
        except Exception as ex:
            st.warning(f"Test failed: {ex}")

    if st.button("Test: typical AI code"):
        ai_sample = (
            "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n"
            "    if n <= 1:\n        return n\n"
            "    dp = [0] * (n + 1)\n    dp[1] = 1\n"
            "    for i in range(2, n + 1):\n        dp[i] = dp[i-1] + dp[i-2]\n"
            "    return dp[n]"
        )
        try:
            enc = tokenizer(
                ai_sample, return_tensors="pt", truncation=True,
                padding="max_length", max_length=max_length
            ).to(DEVICE)
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits, dim=-1)[0].cpu().numpy()
            label = id2label[1 if p[1] >= threshold else 0]
            icon  = "🔴" if label.lower() == "ai" else "🟢"
            st.write(f"{icon} **{label}** | P(ai)={p[1]:.3f}")
        except Exception as ex:
            st.warning(f"Test failed: {ex}")

# ── Zone principale ────────────────────────────────────────────────────────
col_input, col_result = st.columns([3, 2])

with col_input:
    # ── Upload fichier .py ─────────────────────────────────────────────────
    uploaded_file = st.file_uploader(
        "📂 Upload a `.py` file (optional)",
        type=["py"],
        help="Upload a Python source file — its content will be loaded into the editor below.",
    )
    # On ne réinjecte le contenu que si c'est un NOUVEAU fichier, sinon le
    # bloc s'exécuterait à chaque rerun (ex: en tapant dans l'éditeur) et
    # écraserait les modifications de l'utilisateur.
    if uploaded_file is not None and st.session_state.get("_last_uploaded_name") != uploaded_file.name:
        try:
            file_content = uploaded_file.read().decode("utf-8")
            st.session_state[CODE_KEY] = file_content
            st.session_state["_last_uploaded_name"] = uploaded_file.name
            st.session_state["auto_analyze"] = False   # affiche le code mais n'analyse pas automatiquement
            st.success(f"✅ `{uploaded_file.name}` loaded — click **Analyze** to run.")
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

    # Valeur par défaut au premier run uniquement (n'écrase jamais une valeur existante)
    st.session_state.setdefault(CODE_KEY, "")
    code_input = st.text_area(
        "✍️ Paste your **Python** code here:",
        height=300,
        placeholder="def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
        key=CODE_KEY,
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with btn_col2:
        # Le callback on_click s'exécute AVANT le rerun -> le widget est bien vidé
        clear_btn = st.button("🗑️ Clear", use_container_width=True, on_click=clear_code)

    # Démos Python uniquement
    st.divider()
    st.markdown("**Quick tests (Python only):**")
    d1, d2 = st.columns(2)

    DEMO_HUMAN = """\
def primes(n):
    # crible basique, marche bien jusqu'a ~10M
    sieve = [1]*(n+1)
    sieve[0] = sieve[1] = 0
    i = 2
    while i*i <= n:
        if sieve[i]:
            sieve[i*i::i] = [0]*len(sieve[i*i::i])
        i += 1
    return [x for x in range(n+1) if sieve[x]]
"""
    DEMO_AI = """\
def sieve_of_eratosthenes(n: int) -> list[int]:
    \"\"\"
    Return a list of all prime numbers up to and including n
    using the Sieve of Eratosthenes algorithm.

    Args:
        n: Upper bound (inclusive).

    Returns:
        A sorted list of prime numbers <= n.
    \"\"\"
    if n < 2:
        return []

    is_prime = [True] * (n + 1)
    is_prime[0] = False
    is_prime[1] = False

    for i in range(2, int(n**0.5) + 1):
        if is_prime[i]:
            for multiple in range(i * i, n + 1, i):
                is_prime[multiple] = False

    return [i for i in range(2, n + 1) if is_prime[i]]
"""
    d1.button("🟢 Human Python example", use_container_width=True,
              on_click=load_demo, args=(DEMO_HUMAN,))
    d2.button("🔴 AI Python example", use_container_width=True,
              on_click=load_demo, args=(DEMO_AI,))

# Déclenche l'analyse automatiquement si un bouton demo a été cliqué
auto_analyze = st.session_state.pop("auto_analyze", False)

with col_result:
    if (analyze_btn or auto_analyze) and code_input.strip():
        # ── Vérification Python uniquement ────────────────────────────────
        if not is_python_code(code_input):
            st.error(
                "❌ **Python code only.**\n\n"
                "This classifier is trained exclusively on Python snippets. "
                "Please paste valid Python code."
            )
            st.stop()

        cleaned = clean_code(code_input, char_truncate)

        encoding = tokenizer(
            cleaned,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            padding=False,
        )
        input_ids      = encoding["input_ids"][0].tolist()
        attention_mask = encoding["attention_mask"][0].tolist()

        with torch.no_grad():
            logits = model(
                input_ids=torch.tensor([input_ids]).to(DEVICE),
                attention_mask=torch.tensor([attention_mask]).to(DEVICE),
            ).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        ai_prob    = float(probs[1])
        human_prob = float(probs[0])
        pred_class = 1 if ai_prob >= threshold else 0
        pred_label = id2label[pred_class]

        # Stocke pour la section saliency en dessous
        st.session_state["_last_inference"] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pred_class": pred_class,
            "pred_label": pred_label,
            "ai_prob": ai_prob,
            "human_prob": human_prob,
            "logits": logits.cpu().numpy()[0].tolist(),
        }

        # ── Résultat principal ─────────────────────────────────────────────
        if pred_class == 1:
            st.error(f"🤖 **AI-generated code**")
        else:
            st.success(f"✍️ **Human-written code**")

        st.progress(ai_prob, text=f"P(AI) = {ai_prob:.1%}")

        c1, c2 = st.columns(2)
        c1.metric("P(AI)",    f"{ai_prob:.2%}", delta=f"{ai_prob - threshold:+.2%} vs threshold")
        c2.metric("P(Human)", f"{human_prob:.2%}")

        if 0.4 < ai_prob < 0.6:
            st.warning("⚠️ Low confidence — the model is uncertain.")

        # ── Logits debug ──────────────────────────────────────────────────
        with st.expander("📊 Raw logits (debug)"):
            st.write(f"Logit Human : `{logits.cpu().numpy()[0][0]:.4f}`")
            st.write(f"Logit AI    : `{logits.cpu().numpy()[0][1]:.4f}`")
            st.write(f"Threshold   : `{threshold}`")
            st.write(f"Tokens used : `{len(input_ids)}`")

        # ── Préprocessé ───────────────────────────────────────────────────
        with st.expander("🔎 Preprocessed input sent to model"):
            st.code(cleaned, language="python")

    elif analyze_btn or auto_analyze:
        st.warning("Please paste some Python code first.")

# ── Section saliency & tokens ──────────────────────────────────────────────
inf = st.session_state.get("_last_inference")

if inf and (analyze_btn or auto_analyze) and code_input.strip():
    input_ids      = inf["input_ids"]
    attention_mask = inf["attention_mask"]
    pred_class     = inf["pred_class"]
    pred_label     = inf["pred_label"]

    # ── Saliency map ──────────────────────────────────────────────────────
    if show_saliency:
        st.divider()
        st.subheader("🎨 Token Saliency Map")
        st.caption(
            "Gradient × Input importance. "
            "🔴 **Red** = AI signal · 🔵 **Blue** = Human signal"
        )
        try:
            signed, normed = get_token_saliency_signed(model, tokenizer, input_ids, attention_mask, pred_class)
            tokens = tokenizer.convert_ids_to_tokens(input_ids)
            html   = colorize_tokens(tokens, signed, normed)
            st.markdown(
                f'<div style="line-height:2.2; padding:14px; background:#fafafa; '
                f'border-radius:8px; border:1px solid #ddd;">{html}</div>',
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.info(f"Saliency unavailable: {e}")

    # ── Tableau des tokens influents ──────────────────────────────────────
    if show_explain:
        st.divider()
        st.subheader("🔬 Top Influential Tokens")
        try:
            token_scores = get_top_token_importance(
                model, tokenizer, input_ids, attention_mask, top_n=top_n
            )
            if token_scores:
                col_table, col_legend = st.columns([2, 1])
                with col_table:
                    st.caption("Positive score (🔴) = AI signal · Negative score (🔵) = Human signal")
                    rows = []
                    for tok, score in token_scores:
                        direction = "🔴 → AI" if score > 0 else "🔵 → Human"
                        rows.append({
                            "Token":  tok.replace('Ġ', '·').replace('Ċ', '↵'),
                            "Score":  f"{score:+.4f}",
                            "Signal": direction,
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                with col_legend:
                    st.caption("**Interpretation**")
                    st.markdown(
                        "- **High positive score** → token associated with AI style "
                        "(e.g. formatted docstrings, generic names, overly clean structure)\n"
                        "- **High negative score** → token associated with human style "
                        "(e.g. short names, informal comments, shortcuts)\n"
                        "- If top tokens are **common keywords** (`def`, `return`, `for`), "
                        "the model has not learned a strong signal — may indicate insufficient training."
                    )
        except Exception as e:
            st.info(f"Token explanation unavailable: {e}")

# ── Footer ─────────────────────────────────────────────────────────────────
st.divider()
st.caption("PFE 2025/2026 · FST Al-Hoceima · Université Abdelmalek Essaâdi")