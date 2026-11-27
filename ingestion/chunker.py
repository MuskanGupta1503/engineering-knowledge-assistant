
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []

    for document in documents:
        splits = splitter.split_text(document["text"])

        for index, split in enumerate(splits):
            chunks.append({
                "text": split,
                "source": document["source"],
                "page": document["page"],
                "chunk_id": index
            })

    return chunks
