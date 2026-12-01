"""Compute live SHAP and explain the saved model's prediction in plain language."""

import json
from dataclasses import replace
from functools import lru_cache
from threading import Lock

import numpy as np
import pandas as pd
import shap
from matplotlib.figure import Figure

from .check_openrouter import CHAT_MODEL
from .grounded_answer import AnswerPlan, Reply, generate_answer, get_api_key
from .inference import bundle
from .intent_classifier import ROOT
from .prediction import LABELS
from .prediction_features import feature_history


SHAP_LOCK = Lock()


@lru_cache(maxsize=1)
def shap_setup():
    pipeline = bundle["pipeline"]
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    numeric = bundle["numeric_features"]
    scaler = preprocess.named_transformers_["numeric"].named_steps["scale"]
    background = preprocess.transform(feature_history().shap_training_sample()).astype(float)
    background[numeric] = scaler.inverse_transform(background[numeric])

    def predict_for_shap(values):
        encoded = pd.DataFrame(values, columns=background.columns, dtype=float).copy()
        encoded[numeric] = scaler.transform(encoded[numeric])
        return model.predict_proba(encoded)[:, 1]

    return shap.KernelExplainer(predict_for_shap, background, link="identity"), preprocess, scaler


def live_shap(values, probability):
    explainer, preprocess, scaler = shap_setup()
    numeric = bundle["numeric_features"]
    fields = pd.DataFrame([{feature: float(values[feature]) for feature in numeric}])
    readable = preprocess.transform(fields).astype(float)
    readable[numeric] = scaler.inverse_transform(readable[numeric])
    # KernelExplainer uses NumPy's global generator and mutates internal state.
    with SHAP_LOCK:
        random_state = np.random.get_state()
        try:
            np.random.seed(42)
            contributions = explainer.shap_values(readable, nsamples=300, l1_reg=0.0, silent=True)[0]
        finally:
            np.random.set_state(random_state)
    grouped = dict.fromkeys(numeric, 0.0)
    for feature, contribution in zip(readable.columns, contributions, strict=True):
        grouped[feature.removeprefix("missingindicator_")] += float(contribution)
    baseline = float(explainer.expected_value)
    np.testing.assert_allclose(baseline + sum(grouped.values()), probability, atol=1e-6, rtol=0)
    return {"baseline": baseline, "contributions": grouped}


@lru_cache(maxsize=1)
def global_importance():
    archive = pd.read_csv(ROOT / "reports" / "grouped_SHAP.csv", index_col=0).iloc[:, 0]
    return archive.sort_values(ascending=False).to_dict()


def explanation_plan(values, sources, result, local, facts):
    ranked = sorted(local["contributions"].items(), key=lambda item: abs(item[1]), reverse=True)
    above = [(feature, value) for feature, value in ranked if value >= 0.0005][:2]
    below = [(feature, value) for feature, value in ranked if value <= -0.0005][:2]

    def describe(items):
        return " and ".join(f"{LABELS[feature].lower()} ({abs(value) * 100:.1f} percentage points)"
                            for feature, value in items)

    effects = " ".join(sentence for sentence in (
        f"The model's largest increases came from {describe(above)}." if above else "",
        f"Its largest decreases came from {describe(below)}." if below else "",
    ) if sentence) or "The input effects were too small to show at this precision."
    overall = global_importance()
    top = ", ".join(LABELS[feature].lower() for feature in list(overall)[:3])
    context_sentence = f"Across the Milestone 1 explanation sample, the most influential inputs were {top}."
    if facts:
        context_sentence += (f" Before this race, the archive records {facts['podiums']} podium finishes "
                             f"in {facts['appearances']} race appearances at {facts['circuit']}.")
    probability = f"{result['podium_probability']:.2%}"
    label = result["prediction"].lower()
    endings = f"{effects} {context_sentence} These contributions describe how the model uses its inputs."
    accepted = (
        f"The saved model gives a {probability} podium chance and classifies the entry as {label}. {endings}",
        f"The saved model predicts {label} with a podium probability of {probability}. {endings}",
    )
    context = {
        "inputs": {LABELS[feature]: {"value": float(value), "source": sources[feature]}
                   for feature, value in values.items()},
        "model_prediction": result,
        "positive_contributions": [{"feature": LABELS[feature], "probability_change": value} for feature, value in above],
        "negative_contributions": [{"feature": LABELS[feature], "probability_change": value} for feature, value in below],
        "milestone_1_global_mean_absolute_shap": {LABELS[feature]: value for feature, value in overall.items()},
        "earlier_graph_facts": facts,
        "allowed_wordings": accepted,
    }
    return AnswerPlan(context, accepted)


def explain_prediction(values, sources, result, facts=None, *, model=CHAT_MODEL, use_chat=True):
    local = live_shap(values, result["podium_probability"])
    plan = explanation_plan(values, sources, result, local, facts)
    messages = [
        {"role": "system", "content": (
            "Explain the supplied podium prediction to a Formula 1 fan. Use only the provided inputs, "
            "SHAP effects, and earlier circuit facts. Describe model influence without claiming causation. "
            "The probability and class are fixed. Copy exactly one allowed wording as plain text.")},
        {"role": "user", "content": json.dumps(plan.context, ensure_ascii=False)},
    ]
    if use_chat:
        reply = generate_answer(plan, messages, model, get_api_key())
        if reply.fallback_reason:
            reply = replace(reply, answer_source="local_shap")
    else:
        reply = Reply(plan.accepted[0], "local_shap", None, None, {})
    return local, reply, messages


def contribution_plot(local):
    features = sorted(local["contributions"], key=lambda feature: abs(local["contributions"][feature]))
    amounts = [100 * local["contributions"][feature] for feature in features]
    fig = Figure(figsize=(7.6, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.barh([LABELS[feature] for feature in features], amounts,
            color=["#177E70" if value >= 0 else "#B83D49" for value in amounts])
    ax.axvline(0, color="#364152", linewidth=1)
    ax.set_xlabel("Change in model probability (percentage points)")
    ax.set_title(f"Live SHAP · baseline {local['baseline']:.1%}", loc="left")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig
