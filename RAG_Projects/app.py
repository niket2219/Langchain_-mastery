import streamlit as st
from langchain_groq import ChatGroq
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from htmlTemplates import css, bot_template, user_template


os.environ["GROQ_API_KEY"] = ""
model = ChatGroq(model="openai/gpt-oss-120b")


@st.cache_resource
def load_embedding_model():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model


def get_pdf_texts(uploaded_files):
    text = ""
    for pdf in uploaded_files:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()

    return text


def get_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator="\n", chunk_size=1000, chunk_overlap=200, length_function=len)
    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks):
    vector_store = FAISS.from_texts(
        texts=text_chunks, embedding=embedding_model)
    return vector_store


def get_conversation_chain(vector_store):
    memory = ConversationBufferMemory(
        memory_key="chat_history", return_messages=True)
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=model,
        retriever=vector_store.as_retriever(),
        memory=memory
    )
    return conversation_chain


def handle_user_input(user_query):

    response = st.session_state.conversation({"question": user_query})
    st.session_state.chat_history = response["chat_history"]

    for i, message in enumerate(st.session_state.chat_history):
        if i % 2 == 0:
            st.write(user_template.replace(
                '${{MSG}}', message.content), unsafe_allow_html=True)
        else:
            st.write(bot_template.replace(
                '${{MSG}}', message.content), unsafe_allow_html=True)


def main():
    if "conversation" not in st.session_state:
        st.session_state.conversation = None

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    st.write(css, unsafe_allow_html=True)

    with st.spinner("Loading Embedding Model..."):
        global embedding_model
        embedding_model = load_embedding_model()

    st.set_page_config(
        page_title="Chat with Multiple Documents", page_icon=":books:")
    st.header("Chat with Multiple Documents :books:")

    with st.sidebar:
        st.subheader("Your Documents")
        uploaded_files = st.file_uploader(
            "Upload your documents", accept_multiple_files=True)
        for file in uploaded_files:
            st.write("filename:", file.name)

        if st.button("Process"):
            with st.spinner("Processing"):
                # get the pdf texts
                raw_texts = get_pdf_texts(uploaded_files)
                st.write(raw_texts)

                # get the text chunks
                text_chunks = get_text_chunks(raw_texts)
                st.write(f"Number of chunks: {len(text_chunks)}")

                # create the vector store
                vector_store = get_vector_store(text_chunks)
                st.success("Your documents are processed and ready to chat!")

                # Conversation chain
                st.session_state.conversation = get_conversation_chain(
                    vector_store)

    user_query = st.text_input("Ask a question about your documents:")

    if user_query:
        handle_user_input(user_query)


if __name__ == "__main__":
    main()
