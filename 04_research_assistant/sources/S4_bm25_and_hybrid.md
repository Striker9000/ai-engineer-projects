# BM25 and hybrid search
BM25 (Okapi BM25) is a keyword ranking function developed in the 1990s by Stephen Robertson, Karen Sparck Jones and colleagues at City University London, as part of the Okapi retrieval system. It scores a document higher when it contains the query's words, especially rare words, while damping the effect of very long documents.

BM25 is strong at exact matches such as product codes, names and numbers, where embeddings sometimes miss. Embeddings are strong at paraphrases, where keyword search misses.

Hybrid search runs both and merges the rankings. A common merge method is Reciprocal Rank Fusion (RRF), introduced by Cormack, Clarke and Buettcher in 2009, which adds up 1/(k + rank) for each result across the lists.
