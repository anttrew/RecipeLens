import streamlit as st

from retrieval.pipeline import RecipeSearch


st.set_page_config(
    page_title="RecipeLens",
    page_icon="🍳",
    layout="wide"
)


@st.cache_resource
def load_engine():
    return RecipeSearch()


st.title("RecipeLens")
st.caption("Semantic search across 500,000 recipes")

with st.spinner("Loading models and indexes..."):
    engine = load_engine()

methods = {
    "BM25": "bm25",
    "Dense (INT8 + IVF)": "dense",
    "Hybrid (RRF)": "hybrid",
    "Hybrid + Cross-encoder": "hybrid_ce"
}

with st.sidebar:
    st.header("Search settings")

    selected = st.selectbox(
        "Retrieval method",
        list(methods),
        index=3
    )

    st.divider()

    st.markdown("""
    **Corpus:** 500,000 recipes

    **Encoder:** all-MiniLM-L6-v2

    **Index:** IVF-Flat

    **Quantization:** INT8

    **Reranking depth:** 50
    """)

with st.form("search_form"):
    query = st.text_input(
        "What would you like to cook?",
        placeholder="Chocolate chip cookies"
    )

    submitted = st.form_submit_button(
        "Search",
        use_container_width=True
    )

if submitted and query.strip():
    with st.spinner("Searching..."):
        ranking, timings = engine.search(
            query.strip(),
            methods[selected]
        )

    st.session_state["search_result"] = {
        "query": query,
        "method": selected,
        "ranking": ranking,
        "timings": timings
    }

if "search_result" in st.session_state:
    result = st.session_state["search_result"]

    ranking = result["ranking"]
    timings = result["timings"]

    st.subheader(f"Results for: {result['query']}")
    st.caption(result["method"])

    left, right = st.columns(2)

    left.metric("Results", len(ranking))

    right.metric(
        "Search time",
        f"{timings['Total'] * 1000:.1f} ms"
    )

    with st.expander("Execution timings"):
        for name, value in timings.items():
            st.write(f"{name}: {value * 1000:.2f} ms")

    st.divider()

    for rank, doc in enumerate(ranking, 1):
        recipe = engine.document(doc["id"])

        st.subheader(f"{rank}. {doc['title']}")
        st.caption(f"Ranking score: {doc['score']:.4f}")

        with st.expander("View recipe"):
            st.text(recipe["text"])

        st.divider()