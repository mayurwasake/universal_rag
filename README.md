# 🏛️ GATE-RAG: Global Awareness & Topology-based Extraction

**GATE-RAG** is a high-precision Hybrid RAG framework that acts as the "Middle Ground" between **Standard Vector RAG** and **Vectorless (Structure-based) RAG**. It is designed to handle both structured and unstructured data with zero hallucinations by prioritizing logical topology over simple keyword matching.

---

## 🚀 Key Architectural Pillars

### 1. The Intake & Screening
*   **Global Vector Filter:** Acts as a high-speed "funnel" using low-cost vector embeddings (ChromaDB) to narrow massive datasets to the "Top K" relevant documents before expensive LLM processing.
*   **Topology Classifier:** Analyzes the "shape" of the document. If it's unstructured, it routes to the **Mapping Factory**; if structured, it routes directly to the **Logical Stream**.

### 2. The Mapping Factory (Structural Induction)
*   **Two-Tier Summarization:**
    *   **Tier 1 (Cheap Block Summarizer):** Skim-reads large blocks to generate 1-sentence summaries, reducing token noise.
    *   **Tier 2 (LLM Synthetic Architect):** Uses these summaries to build a **Synthetic TOC** (Table of Contents) with precise character-level offsets (`start_char`, `end_char`).

### 3. Dual Storage Streams
*   **Logical Stream (Pink):** Stores the "Map" (Synthetic TOC) for deterministic precision.
*   **Semantic Stream (Blue):** Stores standard text embeddings as a "backup scout" for vibe-matching and redundancy.

### 4. Parallel Speculative Execution
To eliminate reasoning latency, the system concurrently fires:
*   **Cognitive Navigator:** Reasons over the TOC to find the correct Chapter ID (Logical Path).
*   **Speculative Vector Search:** Performs a semantic match to have a candidate answer ready (Semantic Path).

### 5. Surgical Extraction & Verification
*   **Surgical Surgeon:** Uses the Navigator's character indices to perform a **Surgical Slice** of the raw text, ensuring 100% context purity and zero noise.
*   **Critic Agent (The Quality Gate):** An adversarial node that cross-references the Reasoned Answer against the Semantic Path.
*   **Self-Healing Fallback:** If the logic fails verification, the system automatically triggers a **Semantic Fallback** to ensure a grounded response is always delivered.

---

## 📊 GATE-RAG vs. The SOTA

| Feature | Naive RAG | GraphRAG | RAPTOR | **GATE-RAG** |
| :--- | :--- | :--- | :--- | :--- |
| **Logic** | Keyword Vibes | Entity Relations | Recursive Trees | **Topological Mapping** |
| **Precision** | Chunk-based | Node-based | Cluster-based | **Surgical Offset-based** |
| **Cost** | Low | Very High | Medium | **Low (Two-Tier)** |
| **Latency** | Low | High | High | **Low (Parallel)** |

---

## 🛠️ Getting Started

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure Environment:**
   Create a `.env` file with your `OPENAI_API_KEY`.
3. **Run the Engine:**
   ```bash
   python run_us_rag.py
   ```
