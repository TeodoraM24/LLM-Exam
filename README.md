# LLM Course Study Assistant (local LLM + RAG)

A small web app that answers questions about the course material using a **local LLM** (Ollama) and a **hand-written RAG pipeline**. The answers are based on the files in `knowledge/` and cite the file and the page or slide they came from. The project also contains the LLM + RAG half of the linear-regression comparison experiment.

## Prerequisites
- Python 3.10+
- Ollama, either installed directly ([ollama.com](https://ollama.com)) or running in Docker. It must answer on `http://localhost:11434`.

## 1. Start Ollama and pull the models
Ollama has to be running **before** you build the index or start the app. Otherwise you get `ConnectionError ... localhost:11434 ... actively refused it`.

**Option A: Ollama installed directly**
```bash
ollama pull llama3.2:3b            # generation model
ollama pull nomic-embed-text       # embedding model
```

**Option B: Ollama in Docker (recommended)**
The project includes a `docker-compose.yml` that starts only Ollama on port 11434. Docker Desktop must be running.
```bash
docker compose up -d                 # pulls the ollama/ollama image the first time and starts it

docker exec ollama ollama pull llama3.2:3b
docker exec ollama ollama pull nomic-embed-text
```
Stop it with `docker compose down`. The pulled models are kept in the `ollama_data` volume, so you only pull them once. If you already have a container named `ollama` from an older setup, remove it first with `docker rm -f ollama`.

Check that it works: `curl http://localhost:11434` should reply `Ollama is running`, and `ollama list` (or `docker exec ollama ollama list`) should show both models.

Models and settings live in `config.py`.

## 2. Install the Python dependencies
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Build the index (RAG material)
The RAG source material is in `knowledge/`. It contains:
- the course's own slides and notes (PDF)
- a public survey paper on RAG (`2312.10997v5.pdf`, Gao et al., arXiv)
- three short Markdown summaries of key concepts (`ml_concepts.md`, `prompt_engineering_4ts.md`, `rag_basics.md`)

Supported file types are `.md`, `.txt`, `.pdf` and `.pptx`. PDF pages and PowerPoint slides are tagged `[Page N]` / `[Slide N]`, so answers can cite them.

```bash
python build_index.py
```
It prints `Indexed N chunks -> index/knowledge_index.json` when done (currently 362 chunks). With many PDFs this takes a few minutes, during which nothing is printed. Run it again every time you add, change or remove files in `knowledge/`.

## 4. Run the app
```bash
streamlit run app.py               # opens http://localhost:8501
```
In the UI, ask a question, inspect the retrieved chunks and similarity scores, change how many chunks are retrieved (k, default 4), and switch the **Use RAG** toggle off to see the model answer without the material.

## Agent mode (optional extension)
Choose **Agent (tools + reviewer)** in the sidebar, or run `python agent.py "your question"`.
Instead of always retrieving once, the agent decides which tool to call (`search_notes`, `list_note_files`), can search again with a better query, and a second "reviewer" role fact-checks the answer against the retrieved excerpts (one revision allowed). The trace panel shows every step. It needs a model with tool-calling support (`llama3.2:3b` has it). Limits are in `config.py` (`AGENT_MAX_STEPS`, `AGENT_MAX_REVISIONS`).

### Car tool in agent mode
If you have built the experiment index (`python experiment_llm.py --build`, needs `data/mpg_train.csv`), the agent also gets an `estimate_mpg` tool. Describe a car in the chat (cylinders, displacement, horsepower, weight, model year) and the agent retrieves the most similar **training** cars and estimates its mpg from them; if you leave out a spec it asks for it. The tool only retrieves; the LLM does the estimating, and no regression model is used. Because it reads the same training-only index as the experiment, test cars can never be retrieved. Without that index the tool is simply not offered.

## Project structure
| File | Purpose |
|---|---|
| `config.py` | Models, chunking, top-k, experiment settings |
| `rag.py` | Text extraction (.md/.txt/.pdf/.pptx), chunking, embeddings (Ollama), cosine-similarity retrieval |
| `prompts.py` | 4T's system prompts (Traits, Task, Tone, Target) |
| `build_index.py` | Builds the index from `knowledge/` |
| `app.py` | Streamlit interface (plain RAG or agent mode) |
| `pages/Experiment_results.py` | Streamlit page showing the comparison results |
| `agent.py` | Optional tool-using agent (notes search, car-mpg lookup) with reviewer role |
| `test_agent.py` | Offline test of the agent loop with a fake model (no Ollama needed) |
| `experiment_llm.py` | LLM + RAG predictions for the regression comparison |
| `knowledge/` | RAG source material |
| `index/` | Generated indexes (rebuilt by the scripts above) |

## Comparison experiment (LLM + RAG side)
1. The split is in `data/mpg_train.csv`, `data/mpg_test_inputs.csv` and `data/mpg_test_targets.csv` (`car name` removed; paths are set in `config.py`).
2. `python experiment_llm.py --build` - embeds **training rows only** plus `experiment_background/`.
3. `python experiment_llm.py` - predicts the test cars with RAG, prints MAE, saves `results/llm_predictions.csv` (includes the retrieved rows per car).
4. `python experiment_llm.py --no-rag` - same cars without retrieval, saved as `results/llm_predictions_norag.csv`.

The LLM never calls regression code and never sees test targets.

## Testing
- Unit tests (no Ollama needed): `python -m unittest test_agent -v`
- Ask a question only the course material can answer, with RAG on and off, and compare.
- Ask the same question with k = 1, 4 and 8 to see how retrieval affects the answer.
- Ask something the material does not cover; the assistant should say so.
- Delete `index/` and rebuild to confirm reproducibility.

## Troubleshooting
| Message | Meaning and fix |
|---|---|
| `ConnectionError ... localhost:11434 ... actively refused it` | Ollama is not running. Start it (`docker start ollama`) and try again. |
| `skipped <file>.pdf: no extractable text (scanned PDF?)` | The PDF contains only images, often because it was printed from itslearning's viewer. Download the original file instead. Image-only PDFs would need OCR, which is not included. |
| `Ignoring wrong pointing object ...` | Harmless. pypdf found small errors in the PDF's internal structure and repaired them; the text is still read. |
| `skipped <file>.pptx: ...` | The file is damaged or is an old `.ppt`. Re-save it as `.pptx`. |
| `build_index.py` seems to hang | Embedding hundreds of chunks on a CPU takes minutes. Check `docker exec ollama ollama ps`: if `nomic-embed-text` is listed, it is working. |
