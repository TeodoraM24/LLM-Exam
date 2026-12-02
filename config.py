"""
Central configuration. Swapping models or retrieval settings means editing
this file only, never the application code.

Start Ollama (default port 11434) and pull the models once:

    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
"""

# --- Local models (Ollama) --------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
GEN_MODEL = "llama3.2:3b"          # answer generation (small, CPU friendly)
EMBED_MODEL = "nomic-embed-text"   # turns text into vectors for retrieval

# nomic-embed-text was trained with task prefixes; using them improves retrieval.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

# --- Generation -------------------------------------------------------------
TEMPERATURE = 0.2        # app: slightly flexible wording
EXPERIMENT_TEMPERATURE = 0.0   # experiment: deterministic, reproducible

# --- RAG: study assistant app ----------------------------------------------
KNOWLEDGE_DIR = "knowledge"                # course notes: .md, .txt, .pdf, .pptx
INDEX_PATH = "index/knowledge_index.json"  # built by build_index.py
CHUNK_SIZE = 700       # max characters per chunk
CHUNK_OVERLAP = 100    # characters repeated from the previous chunk
TOP_K = 4              # number of chunks retrieved per question

# --- Agent mode (optional extension) ----------------------------------------
AGENT_TEMPERATURE = 0.0   # deterministic tool choices
AGENT_MAX_STEPS = 5       # hard cap on model calls per question (no endless loops)
AGENT_MAX_REVISIONS = 1   # how many times the reviewer may send the answer back

# --- Linear regression comparison experiment --------------------------------
TRAIN_CSV = "data/mpg_train.csv"                 # training rows incl. the mpg column
TEST_INPUTS_CSV = "data/mpg_test_inputs.csv"     # held-out cars: id + inputs only
TEST_TARGETS_CSV = "data/mpg_test_targets.csv"   # held-out answers: id + mpg (used only for scoring)
ID_COLUMN = "id"
TARGET = "mpg"
FEATURES = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "model year",
]
# Units are added to the text so the LLM knows what each number means.
FEATURE_UNITS = {
    "cylinders": "",
    "displacement": " cu in",
    "horsepower": " hp",
    "weight": " lb",
    "model year": "",
}
EXPERIMENT_BACKGROUND_DIR = "experiment_background"
EXPERIMENT_INDEX_PATH = "index/experiment_index.json"
EXPERIMENT_TOP_K = 5
EXPERIMENT_OUTPUT = "results/llm_predictions.csv"
