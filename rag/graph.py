
import re
from typing import TypedDict, List

from rank_bm25 import BM25Plus
from langgraph.graph import StateGraph, START, END


# --------------------------------------------------
# 1. RAG STATE
# --------------------------------------------------

class RAGState(TypedDict):
    question: str
    documents: List[str]
    answer: str
    sources: List[str]
    is_relevant: bool
    is_valid: bool
    retry_count: int
    source_filter: str | None


# --------------------------------------------------
# 2. DENSE RETRIEVAL (CHROMADB)
# --------------------------------------------------

def retrieve_documents(state, collection, embedding_model):
    question = state["question"]
    source_filter = state.get("source_filter")

    if collection.count() == 0:
        return {"documents": [], "sources": []}

    query_vector = embedding_model.embed_query(question)

    query_args = {
        "query_embeddings": [query_vector],
        "n_results": min(4, collection.count()),
        "include": ["documents", "metadatas", "distances"]
    }

    if source_filter:
        query_args["where"] = {"source": source_filter}

    results = collection.query(**query_args)

    documents = results["documents"][0] or []
    metadata = results["metadatas"][0] or []
    distances = results["distances"][0] or []

    relevant_documents = []
    relevant_sources = []

    DISTANCE_THRESHOLD = 1.0

    for document, item, distance in zip(
        documents, metadata, distances
    ):
        if distance <= DISTANCE_THRESHOLD:
            relevant_documents.append(document)
            relevant_sources.append(
                item["source"] if item else "unknown"
            )

    return {
        "documents": relevant_documents,
        "sources": relevant_sources
    }


# --------------------------------------------------
# 3. SPARSE RETRIEVAL (BM25)
# --------------------------------------------------

def keyword_search(
    question,
    collection,
    top_k=4,
    source_filter=None
):
    query_args = {
        "include": ["documents", "metadatas"]
    }

    if source_filter:
        query_args["where"] = {"source": source_filter}

    records = collection.get(**query_args)

    documents = records["documents"] or []
    metadata = records["metadatas"] or []

    if not documents:
        return {"documents": [], "sources": []}

    tokenized_documents = [
        re.findall(r"\b\w+\b", doc.lower())
        for doc in documents
    ]

    tokenized_query = re.findall(
        r"\b\w+\b", question.lower()
    )

    if not tokenized_query:
        return {"documents": [], "sources": []}

    bm25 = BM25Plus(tokenized_documents)
    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    selected_documents = []
    selected_sources = []

    for index in ranked_indices:

        # Require at least one actual query-term match.
        if not any(
            token in tokenized_documents[index]
            for token in tokenized_query
        ):
            continue

        selected_documents.append(documents[index])
        selected_sources.append(
            metadata[index]["source"] if metadata[index] else "unknown"
        )

        if len(selected_documents) >= top_k:
            break

    return {
        "documents": selected_documents,
        "sources": selected_sources
    }


# --------------------------------------------------
# 4. RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):
    scores = {}

    for ranking in [dense_results, sparse_results]:

        for rank, (doc, source) in enumerate(
            zip(ranking["documents"], ranking["sources"]),
            start=1
        ):
            key = (doc, source)

            scores[key] = (
                scores.get(key, 0) + 1 / (k + rank)
            )

    ranked_items = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return {
        "documents": [doc for doc, source in ranked_items],
        "sources": [source for doc, source in ranked_items]
    }


# --------------------------------------------------
# 5. HYBRID SEARCH
# --------------------------------------------------

def hybrid_search(
    question,
    collection,
    embedding_model,
    top_k=4,
    source_filter=None
):
    if collection.count() == 0:
        return {"documents": [], "sources": []}

    # Dense retrieval
    dense_results = retrieve_documents(
        {
            "question": question,
            "source_filter": source_filter
        },
        collection,
        embedding_model
    )

    # Sparse retrieval
    sparse_results = keyword_search(
        question=question,
        collection=collection,
        top_k=top_k,
        source_filter=source_filter
    )

    # Fuse rankings
    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    return {
        "documents": fused_results["documents"][:top_k],
        "sources": fused_results["sources"][:top_k]
    }


# --------------------------------------------------
# 6. DOCUMENT RELEVANCE GRADING
# --------------------------------------------------

def grade_documents(state, llm):
    question = state["question"]
    documents = state["documents"]
    sources = state["sources"]

    relevant_documents = []
    relevant_sources = []

    for document, source in zip(documents, sources):

        prompt = f"""
        Determine whether this document is relevant
        to answering the question.

        Question: {question}

        Document: {document}

        Reply with only YES or NO.
        """

        response = llm.invoke(prompt)
        decision = response.content.strip().upper()

        if decision.startswith("YES"):
            relevant_documents.append(document)
            relevant_sources.append(source)

    return {
        "documents": relevant_documents,
        "sources": list(dict.fromkeys(relevant_sources)),
        "is_relevant": len(relevant_documents) > 0
    }


# --------------------------------------------------
# 7. ANSWER GENERATION
# --------------------------------------------------

def generate_answer(state, llm):

    question = state["question"]
    documents = state["documents"]

    context = "\n\n".join(documents)

    prompt = f"""
    You are an engineering knowledge assistant.

    Answer the question using ONLY the provided context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent reasons, explanations, or assumptions.
    3. If the context describes WHAT happens but not WHY,
       explicitly say the reason is not documented.
    4. If the answer is unavailable, say:
       "I don't have enough information to answer that."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    return {"answer": response.content}


# --------------------------------------------------
# 8. ANSWER VALIDATION
# --------------------------------------------------

def validate_answer(state, llm):

    prompt = f"""
    Check whether the answer is supported by the context.

    Context:
    {" ".join(state["documents"])}

    Question:
    {state["question"]}

    Answer:
    {state["answer"]}

    Reply with only YES or NO.
    """

    response = llm.invoke(prompt)
    decision = response.content.strip().upper()

    return {
        "is_valid": decision.startswith("YES")
    }


# --------------------------------------------------
# 9. QUERY REWRITING
# --------------------------------------------------

def rewrite_query(state, llm):

    question = state["question"]
    chat_history = state.get("chat_history", "")

    prompt = f"""
    Rewrite the user's latest question as a standalone
    question using the conversation history.

    Preserve the original meaning.
    Do not invent missing information.
    If the history does not clarify the question,
    return the original question.

    Conversation history:
    {chat_history}

    Latest question:
    {question}

    Return only the rewritten question.
    """

    response = llm.invoke(prompt)

    return {
        "question": response.content.strip()
    }


# --------------------------------------------------
# 10. ROUTING AND RETRY
# --------------------------------------------------

def route_after_grading(state):
    if state["is_relevant"]:
        return "generate"

    return "no_answer"


def no_answer(state):
    return {
        "answer": "I don't have enough information to answer that.",
        "is_valid": False
    }


def route_after_validation(state):
    if state["is_valid"]:
        return "end"

    if state["retry_count"] < 1:
        return "retry"

    return "no_answer"


def retry_answer(state):
    return {
        "retry_count": state["retry_count"] + 1
    }


# --------------------------------------------------
# 11. BUILD LANGGRAPH WORKFLOW
# --------------------------------------------------

def build_rag_graph(collection, embedding_model, llm):

    workflow = StateGraph(RAGState)

    workflow.add_node(
        "rewrite",
        lambda state: rewrite_query(state, llm)
    )

    workflow.add_node(
        "retrieve",
        lambda state: hybrid_search(
            question=state["question"],
            collection=collection,
            embedding_model=embedding_model,
            top_k=4,
            source_filter=state.get("source_filter")
        )
    )

    workflow.add_node(
        "grade",
        lambda state: grade_documents(state, llm)
    )

    workflow.add_node(
        "generate",
        lambda state: generate_answer(state, llm)
    )

    workflow.add_node(
        "validate",
        lambda state: validate_answer(state, llm)
    )

    workflow.add_node("no_answer", no_answer)
    workflow.add_node("retry", retry_answer)

    workflow.add_edge(START, "rewrite")
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("retrieve", "grade")

    workflow.add_conditional_edges(
        "grade",
        route_after_grading,
        {
            "generate": "generate",
            "no_answer": "no_answer"
        }
    )

    workflow.add_edge("generate", "validate")

    workflow.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "end": END,
            "retry": "retry",
            "no_answer": "no_answer"
        }
    )

    workflow.add_edge("retry", "generate")
    workflow.add_edge("no_answer", END)

    return workflow.compile()
