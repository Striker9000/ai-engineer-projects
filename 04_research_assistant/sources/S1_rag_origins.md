# Where RAG came from
Retrieval-Augmented Generation (RAG) was named in a 2020 paper by Patrick Lewis and colleagues at Facebook AI Research, University College London and New York University, titled "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks". It was presented at NeurIPS 2020.

The original system paired a retriever with a generator. The retriever was Dense Passage Retrieval (DPR), which found relevant Wikipedia passages. The generator was BART, a sequence-to-sequence language model, which wrote the answer while looking at those passages.

The main idea is that a model does not have to memorize every fact in its weights. It can look facts up at answer time. That makes knowledge easier to update: you change the documents, not the model.
