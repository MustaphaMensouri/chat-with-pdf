import streamlit as st
import os
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# --- Text Splitters ---
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- FAISS from community package ---
from langchain_community.vectorstores import FAISS

# --- Use HuggingFace Embeddings instead ---
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Google Gemini Models (only for chat, not embeddings) ---
from langchain_google_genai import ChatGoogleGenerativeAI

# --- Core for prompts ---
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

if "GOOGLE_API_KEY" not in os.environ:
    st.error("GOOGLE_API_KEY not found.")

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    """Splits the text into manageable chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """Embeds text chunks and stores them in a FAISS vector store using HuggingFace Embeddings."""
    # Use local HuggingFace embeddings (no API quota limits)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local("faiss_index")
    return vector_store

def format_docs(docs):
    """Format documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def get_conversational_chain():
    """Creates the chain that connects the Google LLM to the prompt."""
    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details. 
    If the answer is not in the provided context just say, "answer is not available in the context", don't provide the wrong answer.

    Context:
    {context}

    Question: {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    
    # Create chain using LCEL (LangChain Expression Language)
    chain = (
        {"context": lambda x: format_docs(x["docs"]), "question": lambda x: x["question"]}
        | prompt
        | model
        | StrOutputParser()
    )
    
    return chain

def user_input(user_question):
    """Handles the user query and retrieves the answer."""
    # Must use the SAME embedding model for retrieval
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    try:
        new_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        docs = new_db.similarity_search(user_question)
        
        chain = get_conversational_chain()
        
        response = chain.invoke({"docs": docs, "question": user_question})
        
        st.write("Reply: ", response)
    except RuntimeError:
        st.error("Please upload and process a PDF first.")
    except Exception as e:
        st.error(f"An error occurred: {e}")

def main():
    st.set_page_config(page_title="Chat with a Paper (Gemini)", layout="wide")
    st.header("Chat with a Paper using Gemini")

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        user_input(user_question)

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your Paper Files and Click on the Submit & Process Button", accept_multiple_files=True)
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                if pdf_docs:
                    raw_text = get_pdf_text(pdf_docs)
                    text_chunks = get_text_chunks(raw_text)
                    get_vector_store(text_chunks)
                    st.success("Done! You can now ask questions.")
                else:
                    st.warning("Please upload a file first.")

if __name__ == "__main__":
    main()