
def answer_question(question, collection, embedding_model, llm):
    # 1. Convert question into vector
    query_vector = embedding_model.embed_query(question)

    # 2. Retrieve relevant documents
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=4
    )

    retrieved_docs = results["documents"][0]
    metadata = results["metadatas"][0]

    # 3. Handle empty retrieval
    if not retrieved_docs:
        return {
            "answer": "I don't have enough information to answer that.",
            "sources": []
        }

    # 4. Build context
    context = "\n\n".join(retrieved_docs)

    # 5. Generate answer
    prompt = f"""
    You are an engineering knowledge assistant.

    Answer using ONLY the provided context.
    If the answer is unavailable, say you don't have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    # 6. Format readable citations
    sources = list({
        item["source"]
        for item in metadata
        if item.get("source")
    })

    return {
        "answer": response.content,
        "sources": sources
    }
