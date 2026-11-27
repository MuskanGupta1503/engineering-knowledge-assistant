
import streamlit as st
import requests
import uuid

st.set_page_config(
    page_title="Engineering Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

API_URL = "https://engineering-knowledge-assistant.onrender.com"

# Session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
st.sidebar.title("Engineering Assistant")
st.sidebar.write(
    "Upload engineering documents and ask questions."
)

# Upload documents
st.sidebar.subheader("Upload Documents")

uploaded_file = st.sidebar.file_uploader(
    "Choose a document",
    type=["pdf", "txt", "md"]
)

if uploaded_file is not None:
    if st.sidebar.button("Upload Document"):
        try:
            response = requests.post(
                f"{API_URL}/upload",
                files={
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue()
                    )
                },
                timeout=120
            )

            if response.status_code == 200:
                st.sidebar.success("Document uploaded!")
                st.rerun()
            else:
                st.sidebar.error(response.text)

        except requests.exceptions.RequestException:
            st.sidebar.error(
                "Could not connect to backend."
            )


# List uploaded documents
st.sidebar.divider()
st.sidebar.subheader("Uploaded Documents")

try:
    response = requests.get(
        f"{API_URL}/documents",
        timeout=30
    )

    if response.status_code == 200:
        data = response.json()
        documents = data.get("documents", [])

        st.sidebar.caption(
            f"Total documents: {data.get('count', 0)}"
        )

        if documents:
            for document in documents:
                filename = document["filename"]
                chunks = document["chunks"]

                st.sidebar.write(
                    f"📄 **{filename}** ({chunks} chunks)"
                )

                if st.sidebar.button(
                    f"Delete {filename}",
                    key=f"delete_{filename}"
                ):
                    try:
                        delete_response = requests.delete(
                            f"{API_URL}/documents/{filename}",
                            timeout=30
                        )

                        if delete_response.status_code == 200:
                            st.sidebar.success(
                                "Document deleted."
                            )
                            st.rerun()
                        else:
                            st.sidebar.error(
                                delete_response.text
                            )

                    except requests.exceptions.RequestException:
                        st.sidebar.error(
                            "Could not connect to backend."
                        )

        else:
            st.sidebar.info(
                "No documents uploaded yet."
            )

    else:
        st.sidebar.warning(
            "Could not retrieve documents."
        )

except requests.exceptions.RequestException:
    st.sidebar.warning(
        "Could not connect to backend."
    )


# Clear chat
st.sidebar.divider()

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())
    st.rerun()


# Main application
st.title("🤖 Engineering Knowledge Assistant")

st.caption(
    "Ask questions about your engineering documentation."
)


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            st.caption(
                "Sources: "
                + ", ".join(message["sources"])
            )


# Chat input
question = st.chat_input(
    "Ask an engineering question..."
)

if question:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching engineering documents..."
        ):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id
                    },
                    timeout=120
                )

                response.raise_for_status()

                data = response.json()

                answer = data["answer"]
                sources = data.get("sources", [])

                st.markdown(answer)

                if sources:
                    st.caption(
                        "Sources: "
                        + ", ".join(sources)
                    )

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.RequestException:
                error_message = (
                    "Unable to connect to the backend API."
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
