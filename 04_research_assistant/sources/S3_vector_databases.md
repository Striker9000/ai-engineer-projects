# Vector databases
A vector database stores embeddings and finds the ones closest to a query vector. Checking every stored vector one by one (exact search) gets slow at millions of items, so most vector databases use approximate nearest neighbor (ANN) search, which trades a little accuracy for a lot of speed.

A popular ANN method is HNSW (Hierarchical Navigable Small World graphs), described by Yury Malkov and Dmitry Yashunin. It builds layered graphs that let a search jump quickly toward the right neighborhood.

Options range from libraries to full services: FAISS (a library released by Facebook AI Research in 2017), pgvector (an extension that adds vector search to PostgreSQL), and databases such as Chroma, Qdrant, Weaviate and Pinecone. For a few thousand chunks, a plain file or an in-memory list is enough.
