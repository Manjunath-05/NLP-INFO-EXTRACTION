# NLP Knowledge & Relation Extraction App

An interactive Streamlit web application that extracts named entities and semantic relationships from textual data to build and visualize interactive Knowledge Graphs using **spaCy**, **NetworkX**, and **Matplotlib**.

---

## Features

- **Text Processing:** Efficient NLP pipeline leveraging spaCy for named entity recognition (NER) and dependency parsing.
- **Relation Extraction:** Automatically identifies subjects, predicates (relations), and objects from unstructured text.
- **Knowledge Graph Visualization:** Uses NetworkX and Matplotlib to render network graphs representing relationship structures.
- **Cached Execution:** Employs Streamlit caching (`@st.cache_resource`) to ensure fast model loading and seamless user interaction.

---

## Project Structure

```text
nlp/
├── app.py              # Main Streamlit application entry point
├── requirements.txt    # Project dependencies
├── README.md           # Project documentation
└── venv/               # Python virtual environment (ignored by git)
