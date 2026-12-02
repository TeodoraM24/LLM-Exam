# Machine learning concepts

Training means adjusting a model's parameters to reduce an error measure on training data. A model is then evaluated on held-out test data that it has never seen, to estimate how well it generalises. Using test data during training is called data leakage and makes results look better than they really are.

Linear regression fits a straight-line relationship between numerical inputs and a numerical target by minimising squared error. It is fast, interpretable and works very well when the true relationship is roughly linear. Mean absolute error (MAE) is the average size of the prediction errors, in the same unit as the target.

A large language model is trained to predict the next token in text. It is not trained to do arithmetic or to fit numerical data, so for precise numeric prediction a specialised trained model is usually more accurate and cheaper than an LLM.

Data quality matters: missing values, wrong labels and biased samples all limit what any model can learn. In a RAG system, data quality also means how well the source documents are written and chunked.
