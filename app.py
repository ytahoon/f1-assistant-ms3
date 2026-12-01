"""Streamlit chat and prediction views for the Formula 1 companion."""

from dataclasses import asdict

import streamlit as st

from src.ask_f1 import ask, log_turn
from src.entities import EntitySession
from src.grounded_answer import CHAT_MODELS
from src.intent_classifier import ROOT


def display_chat_reply(reply):
    if reply.get("fallback_reason") == "api_error":
        st.caption("API connection error")
    st.write(reply["answer"])


def chat_view():
    st.header("Ask about Formula 1")
    left, right = st.columns(2)
    first = left.selectbox("First chat model", CHAT_MODELS)
    second = right.selectbox("Second chat model", [model for model in CHAT_MODELS if model != first])
    question = st.chat_input("Ask an F1 question or request a podium prediction")
    if question:
        with st.spinner("Checking the archive…"):
            trace = ask(st.session_state.conversation, question, chat_model=first, compare_model=second)
        st.session_state.turns.append((question, trace))
        log_turn(question, trace)
        if trace["status"] == "entities_ready":
            try:
                from src.prediction import prepare_prediction

                with st.spinner("Preparing pre-race inputs…"):
                    st.session_state.scenario = prepare_prediction(trace["entities"])
                st.session_state.explanation_model = first
                st.session_state.scenario_question = question
                st.session_state.scenario_turn = trace
                st.session_state.form_version += 1
                st.session_state.pop("prediction_result", None)
                st.session_state.next_view = "Prediction"
                st.rerun()
            except FileNotFoundError:
                trace["message"] = "The saved Milestone 1 model is missing. See the setup instructions in README.md."
    for question, trace in st.session_state.turns:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            if trace["status"] == "answered":
                primary, secondary = st.columns(2)
                with primary:
                    st.caption(trace["model"])
                    display_chat_reply(trace)
                with secondary:
                    comparison = trace["comparison"]
                    st.caption(comparison["model"])
                    display_chat_reply(comparison)
                with st.expander("Retrieval trace"):
                    st.json({key: trace[key] for key in ("intent", "entities", "query_parameters")})
                    st.code(trace["cypher"], language="cypher")
                    st.json(trace["rows"])
            else:
                st.write(trace["message"])
    with st.sidebar.expander("Cached entities"):
        if st.session_state.turns:
            st.json(st.session_state.turns[-1][1]["cache"])
        else:
            st.caption("Ask a question to start a session.")


def show_prediction(payload):
    from src.prediction_explanation import contribution_plot

    result, local, reply, actual = payload
    probability, classification, finish = st.columns(3)
    probability.metric("Podium probability", f"{result['podium_probability']:.2%}")
    classification.metric("Predicted class", result["prediction"])
    classification.caption(f"Milestone 1 threshold {result['threshold']:.0%}")
    if actual:
        position = f"P{int(actual['position'])}" if actual["position"] is not None else "Unclassified"
        finish.metric("Actual finish", position)
        finish.caption(actual["status"])
    graph, text = st.columns([3, 2])
    with graph:
        st.pyplot(contribution_plot(local), width="stretch")
    with text:
        st.subheader("Why the model gave this score")
        display_chat_reply(asdict(reply))


def prediction_view():
    st.header("Podium prediction")
    try:
        from src.prediction import LABELS, score_prediction
        from src.inference import INPUT_RANGES, INTEGER_INPUTS
    except FileNotFoundError:
        st.error("The saved Milestone 1 model is missing. See the setup instructions in README.md.")
        return

    scenario = st.session_state.get("scenario")
    if scenario:
        st.subheader(scenario.title)
        for notice in scenario.notices:
            st.info(notice)
        if st.button("Start a manual prediction"):
            for key in ("scenario", "scenario_question", "scenario_turn", "prediction_result"):
                st.session_state.pop(key, None)
            st.session_state.form_version += 1
            st.rerun()
    else:
        st.caption("Enter all nine pre-race values. Championship values are from before the race.")

    with st.form(f"prediction_{st.session_state.form_version}"):
        if scenario and any(source.startswith("Default") for source in scenario.sources.values()):
            st.caption("Gray labels mark training medians used as defaults. Review them before predicting.")
        values = {}
        columns = st.columns(3)
        for i, (feature, label) in enumerate(LABELS.items()):
            lower, upper = INPUT_RANGES[feature]
            source = scenario.sources[feature] if scenario else ""
            value = scenario.values[feature] if scenario else None
            units = "%" if feature == "recent_podium_rate" else ""
            integer = feature in INTEGER_INPUTS
            help_text = f"Enter a {'whole number' if integer else 'number'} from {lower} to {upper}{units}."
            if feature.startswith("recent_") or feature == "past_races_used":
                help_text += " Use up to the five previous driver appearances."
            if source:
                styled = f":gray[{source}]" if source.startswith("Default") else source
                label = f"{label}{' (%)' if units else ''} · {styled}"
            elif units:
                label += " (%)"
            values[feature] = columns[i // 3].number_input(
                label, value=float(value) if value is not None else None, step=1.0 if integer else 0.1,
                format="%.12g", help=help_text, key=f"{st.session_state.form_version}_{feature}")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        st.session_state.pop("prediction_result", None)
        try:
            result = score_prediction(values)
        except ValueError as error:
            st.error(str(error))
            return
        from src.prediction_explanation import explain_prediction

        sources = {feature: scenario.sources[feature] if scenario and value == scenario.values[feature] else "Manual"
                   for feature, value in values.items()}
        model = st.session_state.get("explanation_model", CHAT_MODELS[0])
        facts = scenario.graph_facts if scenario else None
        with st.spinner("Calculating live SHAP and preparing the explanation…"):
            try:
                local, reply, prompt = explain_prediction(values, sources, result, facts, model=model)
            except FileNotFoundError:
                st.error("The saved Milestone 1 SHAP summary is missing. See README.md.")
                st.metric("Podium probability", f"{result['podium_probability']:.2%}")
                st.write(f"Predicted class · {result['prediction']}")
                return
        actual = scenario.actual_finish if scenario else None
        st.session_state.prediction_result = (result, local, reply, actual)
        original = st.session_state.get("scenario_turn", {})
        log_turn(st.session_state.get("scenario_question", "Manual podium prediction"), {
            "intent": "Podium prediction", "entities": original.get("entities", {}),
            "values": values, "sources": sources, "result": result, "model": model,
            "graph": scenario.trace if scenario else {}, "prompt": prompt, **asdict(reply),
        })

    if payload := st.session_state.get("prediction_result"):
        show_prediction(payload)
    if scenario and scenario.trace:
        with st.expander("Prediction data sources"):
            for query in scenario.trace.values():
                st.code((ROOT / "graph" / query["template"]).read_text(), language="cypher")
                st.json({"parameters": query["parameters"], "rows": query["rows"]})


def main():
    st.set_page_config(page_title="Formula 1 Podium Companion", layout="wide")
    st.title("Formula 1 Podium Companion")
    if "conversation" not in st.session_state:
        st.session_state.conversation = EntitySession()
        st.session_state.turns = []
        st.session_state.form_version = 0
    if "next_view" in st.session_state:
        st.session_state.view = st.session_state.pop("next_view")
    view = st.sidebar.radio("View", ("Chat", "Prediction"), key="view")
    if view == "Chat":
        chat_view()
    else:
        prediction_view()


if __name__ == "__main__":
    main()
