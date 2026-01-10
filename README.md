# Chat with PDF using Gemini & LangChain

This project is a Streamlit web application that allows users to upload PDF files and chat with their content using Google Gemini, LangChain, FAISS, and HuggingFace embeddings.

The system extracts text from PDFs, splits it into chunks, stores them in a vector database, and retrieves the most relevant content to answer user questions accurately.

## Features

* Upload multiple PDF files
* Text extraction using PyPDF2
* Chunking with LangChain text splitters
* Vector storage with FAISS
* Local HuggingFace embeddings (no API limit)
* Question answering with Google Gemini
* Simple and interactive Streamlit interface

## Requirements

* Python 3.9+
* Google Gemini API Key
* Git

## Installation & Setup

### Clone the repository

```bash
git clone https://github.com/your-username/chat-with-pdf.git
cd chat-with-pdf
```

### Create and activate a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

### Install dependencies

```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt`, create one with:

```bash
pip install streamlit PyPDF2 python-dotenv langchain langchain-community langchain-google-genai faiss-cpu sentence-transformers
```

### Set your Google API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

##  Run the Application

```bash
streamlit run app.py
```

(Replace `app.py` with your file name if different.)

## How to Use

1. Upload one or more PDF files.
2. Click Submit & Process.
3. Wait until processing is complete.
4. Ask questions related to the uploaded PDFs.
5. The system will answer using the document context.

## Technologies Used

* Streamlit
* LangChain
* FAISS
* HuggingFace Sentence Transformers
* Google Gemini API
* PyPDF2
* Python

## Project Structure

```
chat-with-pdf/
│
├── app.py
├── .env
├── faiss_index/
├── README.md
└── requirements.txt
```

## Author

**Mustapha Mansouri**  
Master AI Student