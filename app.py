# app.py
#######################################################
# Streamlit Frontend Local Browser Deployment
#######################################################
import streamlit as st
from src.rag_backend import get_cities, recommend_cafes

st.set_page_config(
    page_title="The Performative Profiler",
    layout="wide",
)

st.title("☕ The Performative Profiler 💚")
st.caption("Tell me your matcha/coffee vibe and I’ll profile your perfect California cafe.")

# Sidebar controls
cities = get_cities()

with st.sidebar:
    st.header("Your vibe")

    drink = st.selectbox(
        "Drink focus",
        ["Matcha", "Latte", "Espresso", "Iced Sweet", "Surprise me"],
    )
    sweetness = st.slider("Sweetness", 1, 5, 3)
    noise = st.slider("Noise level (1 = quiet, 5 = loud)", 1, 5, 2)
    city = st.selectbox("City", cities)
    vibe_text = st.text_area(
        "Describe your vibe",
        "sunny, minimal, plants, good wifi, not too loud",
        height=80,
    )
    k = st.slider("How many cafes to retrieve", 3, 15, 7)

st.markdown("---")
st.subheader("Recommendations")

if st.button("Find my cafes ✨"):
    with st.spinner("Profiling your cafe matches..."):
        recs = recommend_cafes(
            drink=drink,
            sweetness=sweetness,
            noise=noise,
            vibe_text=vibe_text,
            city=city,
            k=k,
        )

    if recs.empty:
        st.warning("No matching cafes found. Try broadening your vibe or another city.")
    else:
        for _, row in recs.head(7).iterrows():
            with st.container(border=True):
                st.markdown(f"### {row['name']}  ·  {row['city']}")
                if "score" in row:
                    st.caption(f"Similarity score: {row['score']:.2f}")
                if "doc_text" in row:
                    snippet = str(row["doc_text"])[:600]
                    st.write(snippet + "…")
