# Embeddings in plain terms
An embedding is a list of numbers (a vector) that represents the meaning of a piece of text. Texts with similar meaning end up with vectors that point in similar directions, even when they share no words. "Refund my ticket" and "get my money back" land close together.

Similarity between two embeddings is usually measured with cosine similarity, which compares the angle between the vectors. A score near 1 means very similar meaning.

Embedding models output a fixed number of dimensions. Common sizes range from 384 to 3072 numbers per text. Word2vec, published by Tomas Mikolov and colleagues at Google in 2013, made word embeddings widely popular.

Embeddings are cheap to compute compared to generating text, so a whole document library can be embedded once and stored.
