
from ingestion.parser import parse_document
from ingestion.chunker import chunk_documents


def ingest_file(file_path, collection, embedding_model):

    documents = parse_document(file_path)

    if not documents:
        return {"message": "No text found", "chunks_added": 0}

    chunks = chunk_documents(documents)

    texts = [chunk["text"] for chunk in chunks]
    vectors = embedding_model.embed_documents(texts)

    ids = [
        f"{chunk['source']}_{chunk['page']}_{chunk['chunk_id']}"
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=[
            {
                "source": chunk["source"],
                "page": chunk["page"] or 0,
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in chunks
        ]
    )

    return {
        "message": "Ingestion successful",
        "chunks_added": len(chunks)
    }


def ingest_files(file_paths, collection, embedding_model):

    results = []

    for file_path in file_paths:
        result = ingest_file(
            file_path,
            collection,
            embedding_model
        )

        results.append({
            "file": file_path,
            **result
        })

    return results
