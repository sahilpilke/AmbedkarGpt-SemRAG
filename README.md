# SEMRAG-Based Ambedkar Knowledge Q&A System

This repository contains an implementation of a **SEMRAG-inspired Retrieval-Augmented Generation (RAG) system** built for the Kalpit Pvt Ltd AI Engineering Internship Technical Assignment.

The system processes a long philosophical text corpus (Ambedkar’s works), builds:
- A **semantic chunked dataset**
- A **Knowledge Graph (KG)** from extracted entities & relations
- **Graph communities** via the Leiden algorithm
- **Local + Global Graph RAG retrieval pipelines**
- A final **LLM-powered answer generator** using contextual prompts

The goal is:
✔ Reliable factual QA  
✔ Minimal hallucination  
✔ Context-grounded reasoning  
✔ Search combining semantic + graph context  

---

## 🔧 Tech Stack

### **1. Text & Chunking**
- PDF Extractor: `pypdf`
- Semantic Chunking using:
  - MiniLM Embeddings
  - Similarity thresholds (θ)
  - Token-limited sub-chunking

### **2. Knowledge Graph (KG)**
- Entity & relation extraction using spaCy NER
- Graph built in `networkx`
- Communities detected with **Leiden algorithm**
- Community summaries generated via LLM

### **3. Retrieval Engine**
Implements **SEMRAG-style retrieval**:
- **Local Graph RAG** (entity-aware chunk selection)
- **Global Graph RAG** (community-level summaries)
- **Hybrid ranking** (semantic + graph reasoning)

### **4. LLM**
Runs locally via **Ollama**, model:
- `mistral`

### **5. Configuration**
Editable in:
```
config.yaml
```

---

## 📁 Project Structure

```
project/
│
├── main.py                          # Entry point
├── config.yaml                      # Global settings
│
├── data/
│   ├── Ambedkar_book.pdf
│   └── processed/
│
├── src/
│   ├── ingest/
│   │   └── pdf_loader.py
│   ├── chunking/
│   │   └── semantic_chunker.py
│   ├── graph/
│   │   ├── entity_extractor.py
│   │   ├── kg_builder.py
│   │   ├── community_detector.py
│   │   └── summarize_communities.py
│   ├── retrieval/
│   │   ├── local_search.py
│   │   ├── global_search.py
│   │   └── ranker.py
│   └── llm/
│       ├── llm_client.py
│       └── prompt_templates.py
│
└── tests/
    ├── test_chunking.py
    └── test_graph.py
```

---

## ▶️ Running the Project

### **1. Create venv**
```
python -m venv .venv
.\.venv\Scriptsctivate
```

### **2. Install dependencies**
```
pip install -r requirements.txt
```

### **3. Ensure Ollama is running**
```
ollama pull mistral
```

### **4. Run**
```
python main.py
```

---

## 🧪 Testing

```
python tests/test_chunking.py
python tests/test_graph.py
```

---

## 🔍 Features Implemented from Technical Assignment

- PDF → Chunk pipeline
- Semantic threshold–driven chunk merging
- Subchunk generation (128 tokens)
- MiniLM embedding pipeline
- Entity + Relation extraction
- Knowledge Graph creation
- Graph Communities (Leiden)
- Community Summaries
- Local Graph RAG (entity-aware)
- Global Graph RAG (community-aware)
- Hybrid search + scoring
- Final LLM response grounded only in context
- No hallucination — returns:  
  **“Information not available in the document.”**

---

## 📝 Notes

This repository closely follows the **SEMRAG research workflow** specified in the assignment while remaining optimized for interview demonstration requirements.
