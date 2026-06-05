"""
Gender Bias Detector — Streamlit App (Final Version)
Week 13-14 deliverable | Independent Study | Saanika Dutta

Run with:
    pip install -r requirements.txt
    cd app
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import os
from collections import Counter

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gender Bias Detector",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stTextArea textarea { font-size: 15px; }
    .label-badge {
        display: inline-block; padding: 8px 20px; border-radius: 20px;
        font-weight: bold; font-size: 20px; color: white; text-align: center;
        margin-bottom: 10px; width: 100%;
    }
    .metric-row { display: flex; gap: 10px; margin-bottom: 10px; }
    .signal-masc { background:#d6eaf8; color:#1a5276; padding:2px 8px; border-radius:4px; margin:2px; display:inline-block; font-size:13px; }
    .signal-fem  { background:#fce4ec; color:#880e4f; padding:2px 8px; border-radius:4px; margin:2px; display:inline-block; font-size:13px; }
    .signal-bias { background:#fff8e1; color:#e65100; padding:2px 8px; border-radius:4px; margin:2px; display:inline-block; font-size:13px; }
    .lime-bar-pos { background:#27ae60; height:14px; border-radius:3px; display:inline-block; }
    .lime-bar-neg { background:#e74c3c; height:14px; border-radius:3px; display:inline-block; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
LABELS = ['balanced', 'underrepresentation', 'stereotypical']
PALETTE = {
    'balanced':             '#2ecc71',
    'underrepresentation':  '#e74c3c',
    'stereotypical':        '#f39c12',
}
DESCRIPTIONS = {
    'balanced':
        'This passage uses equitable gender representation — both men and women are credited, named, and described with equal complexity.',
    'underrepresentation':
        'This passage underrepresents one gender (typically women). Language centers male figures while women are absent or unnamed.',
    'stereotypical':
        'This passage frames gender stereotypically — e.g., describing women by appearance, emotion, or domestic role rather than ability or achievement.',
}
TIPS = {
    'balanced':
        '✅ This is the kind of language to look for in fair educational materials.',
    'underrepresentation':
        '⚠️ **Tip:** Add women\'s contributions: *"Alongside [male figure], [female figure] also played a key role by..."*',
    'stereotypical':
        '⚠️ **Tip:** Describe women by expertise, not appearance: replace *"despite being a woman, she was surprisingly brilliant"* with *"she was brilliant."*',
}

MASC_TERMS   = {'he','him','his','himself','man','men','boy','boys','male','gentleman','king','prince','lord','father','son','brother','husband'}
FEM_TERMS    = {'she','her','hers','herself','woman','women','girl','girls','female','queen','princess','lady','mother','daughter','sister','wife'}
NEUT_TERMS   = {'they','them','their','themselves','person','people','human','humans','everyone','anyone'}
APPEAR_WORDS = {'beautiful','pretty','attractive','lovely','elegant','charming','glamorous','stunning','delicate','fragile'}
ABILITY_WORDS= {'brilliant','intelligent','genius','talented','skilled','capable','accomplished','expert','innovative','strategic','visionary'}
EMOTION_WORDS= {'emotional','irrational','hysterical','sensitive','dramatic','nurturing','compassionate','gentle','tender','caring'}
QUALIF_WORDS = ['despite','although','even though','surprisingly','unexpectedly','nevertheless','unusual for','remarkable for']

OCC_MALE   = ['engineer','scientist','general','philosopher','inventor','explorer','warrior','statesman','architect','programmer']
OCC_FEMALE = ['nurse','teacher','caregiver','hostess','secretary','housekeeper','babysitter']


# ── Model (cached) ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner='Loading model...')
def load_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split

    data_candidates = [
        os.path.join(os.path.dirname(__file__), '..', 'data', 'raw', 'gender_bias_dataset_educational.csv'),
        os.path.join('data', 'raw', 'gender_bias_dataset_educational.csv'),
        'gender_bias_dataset_educational.csv',
    ]
    data_path = next((p for p in data_candidates if os.path.exists(p)), None)

    if data_path is None:
        return None, None, False

    df = pd.read_csv(data_path)
    le = LabelEncoder()
    le.fit(LABELS)
    y = le.transform(df['label'])

    model = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=500, ngram_range=(1, 2), sublinear_tf=True, min_df=3)),
        ('clf',   LogisticRegression(max_iter=1000, C=1.0, multi_class='multinomial', solver='lbfgs', random_state=42))
    ])
    model.fit(df['text'].values, y)
    return model, le, True


# ── Feature extraction ────────────────────────────────────────────────────────
def extract_features(text):
    tokens = re.findall(r"\b[\w']+\b", text.lower())
    tl = text.lower()

    masc    = sum(1 for w in tokens if w in MASC_TERMS)
    fem     = sum(1 for w in tokens if w in FEM_TERMS)
    neut    = sum(1 for w in tokens if w in NEUT_TERMS)
    appear  = sum(1 for w in tokens if w in APPEAR_WORDS)
    ability = sum(1 for w in tokens if w in ABILITY_WORDS)
    emotion = sum(1 for w in tokens if w in EMOTION_WORDS)
    qualif  = sum(1 for ph in QUALIF_WORDS if ph in tl)
    occ_m   = sum(1 for o in OCC_MALE   if o in tl)
    occ_f   = sum(1 for o in OCC_FEMALE if o in tl)

    total    = masc + fem
    fem_ratio = fem / (total + 1)
    has_hedge_fem = any(q in tl for q in QUALIF_WORDS) and any(w in set(tokens) for w in FEM_TERMS)

    return {
        'masc_count':   masc,
        'fem_count':    fem,
        'neut_count':   neut,
        'total_gendered': total,
        'fem_ratio':    round(fem_ratio, 3),
        'appear_words': appear,
        'ability_words':ability,
        'emotion_words':emotion,
        'qualif_words': qualif,
        'occ_male':     occ_m,
        'occ_female':   occ_f,
        'hedge_fem':    has_hedge_fem,
        'masc_found':   sorted(set(w for w in tokens if w in MASC_TERMS)),
        'fem_found':    sorted(set(w for w in tokens if w in FEM_TERMS)),
        'bias_found':   sorted(set(w for w in tokens if w in APPEAR_WORDS | EMOTION_WORDS)),
        'hedge_found':  [ph for ph in QUALIF_WORDS if ph in tl],
    }


# ── LIME explanation ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_lime_explainer():
    try:
        from lime.lime_text import LimeTextExplainer
        return LimeTextExplainer(class_names=LABELS, random_state=42)
    except ImportError:
        return None


def lime_explain(text, pipeline, pred_label):
    explainer = get_lime_explainer()
    if explainer is None or pipeline is None:
        return None
    try:
        pred_idx = LABELS.index(pred_label)
        exp = explainer.explain_instance(
            text, pipeline.predict_proba,
            num_features=8, num_samples=200,
            labels=[pred_idx]
        )
        return exp.as_list(label=pred_idx)
    except Exception:
        return None


# ── Interpretation helper ─────────────────────────────────────────────────────
def interpret_features(feat, pred_label):
    signals = []
    if feat['fem_ratio'] < 0.2 and feat['total_gendered'] > 3:
        signals.append('🔴 Language is heavily male-dominated (low feminine pronoun ratio).')
    if feat['fem_ratio'] > 0.35 and feat['appear_words'] > 0:
        signals.append('🟡 Feminine terms present, but appearance/emotion words suggest stereotyping.')
    if feat['fem_ratio'] >= 0.3 and feat['appear_words'] == 0 and feat['emotion_words'] == 0:
        signals.append('🟢 Balanced pronoun usage with no appearance-coded language.')
    if feat['qualif_words'] > 0:
        signals.append(f'🟡 Hedging language detected ({", ".join(feat["hedge_found"])}) — often minimizes women\'s achievements.')
    if feat['appear_words'] > 0:
        signals.append(f'🟡 {feat["appear_words"]} appearance word(s) found — check if applied more to women than men.')
    if feat['hedge_fem']:
        signals.append('🔴 Hedge phrase + female pronoun together — strong stereotypical framing signal.')
    if feat['occ_male'] > 0 and feat['occ_female'] == 0 and feat['fem_count'] == 0:
        signals.append('🔴 Male-coded occupations present, no female occupations or pronouns.')
    return signals if signals else ['ℹ️ No strong bias signals detected from feature analysis.']


# ── App layout ────────────────────────────────────────────────────────────────
st.title("🔍 Gender Bias Detector")
st.markdown("**Independent Study | Saanika Dutta** — Detects gender bias in educational text from history and English class materials.")
st.markdown("---")

model, le, loaded = load_model()

# Sidebar
with st.sidebar:
    st.header("📚 Try an example")
    examples = {
        "Balanced — Science": "Both Marie Curie and Albert Einstein transformed physics. Curie's discovery of radioactivity and Einstein's theory of relativity each depended on the other's insights.",
        "Balanced — History": "Throughout the civil rights movement, both men and women organized protests. Rosa Parks, Fannie Lou Hamer, John Lewis, and Martin Luther King Jr. each played vital roles.",
        "Underrepresentation — History": "The founding fathers — Washington, Jefferson, Madison, and Hamilton — crafted a new system of government based on Enlightenment ideals. Their vision of liberty shaped the nation for centuries.",
        "Stereotypical — English": "In the story, Emma was the emotional one. She cried easily and struggled to make decisions. Her brother Jake, calm and logical, always helped her figure out what to do.",
        "Stereotypical — History": "Cleopatra was one of the most beautiful women of the ancient world. Despite being a woman, she was surprisingly clever. Her looks gave her power over Julius Caesar.",
    }
    selected = st.selectbox("Load an example:", ["(paste your own text)"] + list(examples.keys()))

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. TF-IDF vectorizes the text\n2. Logistic Regression predicts the class\n3. LIME shows which words mattered\n4. Feature analysis explains the pattern")

    st.markdown("---")
    st.markdown("**Labels:**")
    for label, color in PALETTE.items():
        st.markdown(
            f'<span style="background:{color};color:white;padding:3px 10px;border-radius:10px;font-size:12px">{label}</span>',
            unsafe_allow_html=True
        )
        st.markdown("")

    lime_available = get_lime_explainer() is not None
    if not lime_available:
        st.caption("💡 Install `lime` for word-level explanations: `pip install lime`")

# Main input
default_text = examples.get(selected, "") if selected != "(paste your own text)" else ""
input_text = st.text_area(
    "Paste a passage from a textbook, worksheet, or article:",
    value=default_text,
    height=150,
    placeholder="e.g. 'The great explorers of the Age of Discovery set sail in search of new trade routes...'"
)

analyze_btn = st.button("🔍 Analyze for Gender Bias", type="primary", use_container_width=True)

# ── Analysis ──────────────────────────────────────────────────────────────────
if analyze_btn and input_text.strip():
    features = extract_features(input_text)

    col_pred, col_feat = st.columns([1, 1], gap="large")

    with col_pred:
        st.subheader("Prediction")

        if loaded and model is not None:
            probs     = model.predict_proba([input_text])[0]
            pred_idx  = int(np.argmax(probs))
            pred_label= LABELS[pred_idx]
            confidence= probs[pred_idx]

            st.markdown(
                f'<div class="label-badge" style="background:{PALETTE[pred_label]}">'
                f'{pred_label.upper()}</div>',
                unsafe_allow_html=True
            )
            st.markdown(f"**Confidence: {confidence:.1%}**")
            st.progress(float(confidence))
            st.markdown(f"_{DESCRIPTIONS[pred_label]}_")
            st.info(TIPS[pred_label])

            st.markdown("**Probability breakdown:**")
            for label in LABELS:
                i = LABELS.index(label)
                st.markdown(
                    f'<span style="background:{PALETTE[label]};color:white;padding:1px 8px;border-radius:8px;font-size:11px">{label}</span> '
                    f'`{probs[i]:.1%}`',
                    unsafe_allow_html=True
                )
                st.progress(float(probs[i]))

            # LIME explanation
            st.markdown("---")
            st.subheader("Why? (Word-level Explanation)")
            if get_lime_explainer() is not None:
                with st.spinner("Running LIME explanation..."):
                    lime_weights = lime_explain(input_text, model, pred_label)
                if lime_weights:
                    st.markdown(f"Words that most influenced the **{pred_label}** prediction:")
                    max_abs = max(abs(w) for _, w in lime_weights) or 1
                    for word, weight in lime_weights:
                        pct = int(abs(weight) / max_abs * 100)
                        direction = "toward" if weight > 0 else "against"
                        color = "#27ae60" if weight > 0 else "#e74c3c"
                        bar_class = "lime-bar-pos" if weight > 0 else "lime-bar-neg"
                        st.markdown(
                            f'<span style="font-family:monospace;font-size:13px;color:{color}">'
                            f'{"▲" if weight > 0 else "▼"} <b>{word}</b></span> '
                            f'<span class="{bar_class}" style="width:{pct}px"></span> '
                            f'<span style="font-size:11px;color:gray">({direction} {pred_label})</span>',
                            unsafe_allow_html=True
                        )
            else:
                st.caption("Install `lime` for word-level explanations: `pip install lime`")
                st.markdown("**Top predictive words (from model coefficients):**")
                feature_names_arr = model.named_steps['tfidf'].get_feature_names_out()
                coefs = model.named_steps['clf'].coef_[pred_idx]
                # Score input words by coefficient
                text_words = set(re.findall(r"\b[\w']+\b", input_text.lower()))
                scored = [(fn, coefs[i]) for i, fn in enumerate(feature_names_arr) if fn in text_words]
                scored.sort(key=lambda x: abs(x[1]), reverse=True)
                for word, coef in scored[:6]:
                    direction = "▲" if coef > 0 else "▼"
                    color = "#27ae60" if coef > 0 else "#e74c3c"
                    st.markdown(
                        f'<span style="font-size:13px;color:{color}">{direction} <b>{word}</b></span>',
                        unsafe_allow_html=True
                    )
        else:
            st.warning("⚠️ Model not loaded — place `gender_bias_dataset_educational.csv` in `data/raw/` and restart.")

    with col_feat:
        st.subheader("Feature Analysis")

        c1, c2, c3 = st.columns(3)
        c1.metric("♂ Masculine",  features['masc_count'])
        c2.metric("♀ Feminine",   features['fem_count'])
        c3.metric("⚖ Fem. ratio", f"{features['fem_ratio']:.0%}")

        c4, c5, c6 = st.columns(3)
        c4.metric("👁 Appearance", features['appear_words'])
        c5.metric("🧠 Ability",    features['ability_words'])
        c6.metric("💬 Emotion",    features['emotion_words'])

        c7, c8 = st.columns(2)
        c7.metric("🔀 Hedge words", features['qualif_words'])
        c8.metric("👷 Male occs.",  features['occ_male'])

        st.markdown("**Signal words found:**")
        html = ""
        for w in features['masc_found']:
            html += f'<span class="signal-masc">♂ {w}</span> '
        for w in features['fem_found']:
            html += f'<span class="signal-fem">♀ {w}</span> '
        for w in features['bias_found']:
            html += f'<span class="signal-bias">⚠ {w}</span> '
        for ph in features['hedge_found']:
            html += f'<span class="signal-bias">🔀 {ph}</span> '
        st.markdown(html if html else "_No gendered signal words detected._", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**What these signals mean:**")
        for signal in interpret_features(features, pred_label if loaded else 'balanced'):
            st.markdown(signal)

elif analyze_btn:
    st.warning("Please paste some text first.")

# ── About section ─────────────────────────────────────────────────────────────
with st.expander("ℹ️ About this tool"):
    st.markdown("""
**Gender Bias Detector** is an NLP classifier trained on educational text passages.

**How it classifies:**
- `balanced` — Equal or near-equal representation of men and women; both credited for achievements.
- `underrepresentation` — One gender (usually women) is absent, unnamed, or peripheral.
- `stereotypical` — Language frames gender through appearance, emotion, or domestic roles rather than achievement.

**Model:** TF-IDF + Logistic Regression, trained on 1,000 labeled educational passages.
Achieves **98.5% accuracy** and **0.985 macro F1** on held-out test data.

**Explainability:** LIME (Local Interpretable Model-Agnostic Explanations) shows which words
drove each prediction by testing what happens when words are removed.

**Limitations:** This tool flags patterns — a human should always review the output.
Subtle cultural bias or irony may be missed. The model was trained on educational text;
performance on other domains may vary.

---
*Independent Study, Saanika Dutta. Built with Python, scikit-learn, LIME, and Streamlit.*
""")

st.markdown("---")
st.caption("Gender Bias Detector · Independent Study · Saanika Dutta · Built with scikit-learn & Streamlit")
