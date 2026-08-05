import streamlit as st
import spacy
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Page Configuration
st.set_page_config(page_title="Information Extraction Pipeline", layout="wide")

# Load spaCy model with caching for performance
@st.cache_resource
def load_nlp_model():
    return spacy.load("en_core_web_sm")

nlp = load_nlp_model()

st.title("🔍 Information Extraction System")
st.markdown("""
This application extracts **POS tags**, **Named Entities**, **Entity Relationships**, **Events**, and a **Temporal Sequence** from small or large text corpora.
""")

# Input section: Support both direct text input and large file uploads
st.header("1. Input Text Data")
uploaded_file = st.file_uploader("Upload a text file (.txt) for large corpora", type=["txt"])
text_input = st.text_area("Or paste your text corpus here:", height=200)

raw_text = ""
if uploaded_file is not None:
    raw_text = uploaded_file.read().decode("utf-8")
elif text_input.strip() != "":
    raw_text = text_input.strip()

if st.button("Run Extraction Pipeline"):
    if not raw_text:
        st.warning("Please enter text or upload a file first.")
    else:
        st.info("Processing corpus... Please wait.")
        
        # Split large text into smaller paragraph chunks for efficient batch processing
        chunks = [c.strip() for c in raw_text.split("\n") if c.strip()]
        if not chunks:
            chunks = [raw_text]
            
        docs = list(nlp.pipe(chunks))
        
        pos_data = []
        ner_data = []
        relation_data = []
        event_data = []

        # Process each document chunk
        for doc in docs:
            # 1. POS Tagging
            for token in doc:
                if not token.is_punct and not token.is_space:
                    pos_data.append({"Text": token.text, "Lemma": token.lemma_, "POS": token.pos_, "Tag": token.tag_})

            # 2. Named Entity Recognition
            for ent in doc.ents:
                ner_data.append({"Entity": ent.text, "Label": ent.label_, "Explanation": spacy.explain(ent.label_)})

            # 3. Dependency-based Relation Extraction & Event Extraction per sentence
            for sent in doc.sents:
                subject = ""
                object_ = ""
                verb = ""
                
                for token in sent:
                    # Capture subjects and objects tied to verbs
                    if "subj" in token.dep_:
                        subject = token.text
                    if "obj" in token.dep_:
                        object_ = token.text
                    if token.pos_ == "VERB":
                        verb = token.lemma_
                        # Record verb-centric events
                        event_data.append({"Event Action": token.text, "Lemma": token.lemma_, "Sentence Context": sent.text})

                if subject and object_ and verb:
                    relation_data.append({"Subject": subject, "Relation/Verb": verb, "Object": object_})

        # Data Cleaning into DataFrames
        df_pos = pd.DataFrame(pos_data)
        df_ner = pd.DataFrame(ner_data).drop_duplicates()
        df_relations = pd.DataFrame(relation_data).drop_duplicates()
        df_events = pd.DataFrame(event_data).drop_duplicates()

        # Display Pipeline Explanatory Overview (Deliverable: Short Report)
        st.markdown("---")
        st.header("2. Pipeline Explanation")
        with st.expander("Click to view how the extraction pipeline works"):
            st.write("""
            - **Tokenization & POS Tagging:** Text is split into tokens and categorized into grammatical categories using spaCy's statistical models.
            - **Named Entity Recognition (NER):** Detects real-world objects like organizations, people, locations, and time expressions (`DATE`, `TIME`).
            - **Relation Extraction:** Employs dependency parsing to identify `Subject-Verb-Object` (SVO) triads within sentence structures.
            - **Event Extraction & Temporal Ordering:** Isolates key actions (verbs) and maps them sequentially alongside detected temporal entities (`DATE`/`TIME`).
            """)

        # Deliverables Visual Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["🏷️ Annotated POS & Entities", "📊 Entity & Relation Tables", "⏱️ Temporal Sequence", "🕸️ Knowledge Graph"])

        with tab1:
            st.subheader("Parts of Speech (POS)")
            st.dataframe(df_pos.head(100), use_container_width=True)
            
            st.subheader("Named Entities")
            st.dataframe(df_ner, use_container_width=True)

        with tab2:
            st.subheader("Extracted Entity Relations (SVO Framework)")
            if not df_relations.empty:
                st.dataframe(df_relations, use_container_width=True)
            else:
                st.info("No direct Subject-Verb-Object relationships extracted.")

        with tab3:
            st.subheader("Event Timeline & Temporal Ordering")
            # Extract date/time entities for temporal sequencing
            time_entities = df_ner[df_ner["Label"].isin(["DATE", "TIME"])] if not df_ner.empty else pd.DataFrame()
            
            col1, col2 = st.col_columns(2) if hasattr(st, 'col_columns') else (st.columns(2))
            with col1:
                st.write("**Detected Events (Actions):**")
                st.dataframe(df_events, use_container_width=True)
            with col2:
                st.write("**Temporal Markers Found:**")
                st.dataframe(time_entities, use_container_width=True)

        with tab4:
            st.subheader("Knowledge Relation Graph")
            if not df_relations.empty:
                G = nx.DiGraph()
                for _, row in df_relations.iterrows():
                    G.add_edge(row["Subject"], row["Object"], label=row["Relation/Verb"])

                fig, ax = plt.subplots(figsize=(10, 6))
                pos = nx.spring_layout(G, k=0.8)
                nx.draw(G, pos, with_labels=True, node_color='skyblue', node_size=2000, font_size=10, font_weight='bold', ax=ax)
                edge_labels = nx.get_edge_attributes(G, 'label')
                nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax)
                st.pyplot(fig)
            else:
                st.info("Insufficient relational data to plot graph.")