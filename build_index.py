"""Build the vector index for the study-assistant app from the files in
knowledge/ (.md, .txt, .pdf and .pptx).

Run once, and again whenever you edit the notes:
    python build_index.py
"""

import config
import rag

if __name__ == "__main__":
    records = rag.load_markdown_chunks(config.KNOWLEDGE_DIR)
    if not records:
        raise SystemExit(f"No .md, .txt, .pdf or .pptx files found in {config.KNOWLEDGE_DIR}/")
    rag.build_index(records, config.INDEX_PATH)
