# Retrieval-augmented generation (RAG)

RAG combines a language model with a search step. Instead of relying only on what the model learned during training, the system first retrieves relevant passages from a document collection and adds them to the prompt. The model then answers using that retrieved context.

The usual pipeline has four steps: split the documents into chunks, convert each chunk into an embedding vector, store the vectors, and at question time embed the question and retrieve the chunks whose vectors are most similar.

An embedding is a list of numbers that represents the meaning of a text. Texts with similar meaning get vectors that point in similar directions. Similarity is often measured with cosine similarity, which compares the angle between two vectors and ignores their length.

Chunk size matters. Chunks that are too small lose context, and chunks that are too large dilute the meaning and waste space in the prompt. A small overlap between chunks helps avoid cutting an idea in half.

RAG reduces hallucination because the answer can be grounded in a source, and it lets a model use private or recent information without retraining. It does not guarantee correctness: retrieval can miss the right chunk, and a small model can ignore the provided context.
