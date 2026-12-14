
import pandas as pd
import streamlit as st
from pathlib import Path

POOL = Path("data/golden_set/annotation_pool.csv")
OUTPUT = Path("data/golden_set/annotations.csv")

st.set_page_config(
    page_title="RecipeLens Annotation",
    layout="wide"
)

if OUTPUT.exists():
    df = pd.read_csv(OUTPUT)
else:
    df = pd.read_csv(POOL)

st.title("RecipeLens — Relevance Annotation")

completed = df["relevance"].notna().sum()
remaining = df[df["relevance"].isna()]

st.progress(completed / len(df))
st.write(f"Annotated: {completed} / {len(df)}")

if remaining.empty:
    st.success("Annotation completed!")
    st.stop()

idx = remaining.index[0]
doc = df.loc[idx]

st.caption(f"{doc['query_id']} | {doc['category']}")
st.header(doc["query"])

st.divider()

st.subheader(doc["title"])

left, right = st.columns(2)

with left:
    st.markdown("### Ingredients")

    for ingredient in doc["ingredients"].split("; "):
        st.write(f"• {ingredient}")

with right:
    st.markdown("### Directions")
    st.write(doc["directions"])

st.divider()


def annotate(value):
    df.loc[idx, "relevance"] = value
    df.to_csv(OUTPUT, index=False)
    st.rerun()


a, b, c = st.columns(3)

if a.button("0 — Not relevant", use_container_width=True):
    annotate(0)

if b.button("1 — Partially relevant", use_container_width=True):
    annotate(1)

if c.button("2 — Highly relevant", use_container_width=True):
    annotate(2)

if completed and st.button("Undo last annotation"):
    previous = df.index[
        df["relevance"].notna()
    ][-1]

    df.loc[previous, "relevance"] = float("nan")
    df.to_csv(OUTPUT, index=False)
    st.rerun()
