# Chunking documents
Before indexing, documents are split into chunks, because a model's context window is limited and because smaller pieces make retrieval more precise.

Chunks that are too small lose context: a sentence like "This does not apply to VIP tables" means nothing without the section around it. Chunks that are too large bury the relevant sentence among unrelated text and cost more tokens.

Common approaches: fixed size (for example 500 to 1,000 characters) with some overlap between neighbors, splitting on document structure such as headings and paragraphs, and attaching metadata (file name, section title, page number) to each chunk so answers can cite where facts came from.
