# 🤖 Context-Aware AI Chatbot using LangChain & HuggingFace

## 🧩 Problem Statement

Traditional chatbots struggle to provide accurate and contextual responses when dealing with large amounts of domain-specific knowledge stored in documents. This task aims to solve that problem by building a **context-aware AI chatbot** capable of answering questions based on a custom corpus related to Artificial Intelligence using open-source tools.

## 🎯 Objective

Build a conversational chatbot using LangChain and HuggingFace that:
- Understands and answers user queries about Artificial Intelligence from a local `.txt` file.
- Uses document retrieval and embeddings to enhance response relevance.
- Is completely free and does not require paid APIs.

## 🛠️ Methodology / Approach

1.  **Document Preparation**: A `.txt` file on Artificial Intelligence was loaded and split using `CharacterTextSplitter`.
2.  **Embedding Generation**: Used `sentence-transformers/all-MiniLM-L6-v2` to convert text into vector embeddings.
3.  **Vector Store (FAISS)**: Stored embeddings using FAISS for fast similarity search.
4.  **Question Answering (QA)**: Implemented RetrievalQA with `google/flan-t5-small` using HuggingFacePipeline for answering queries.
5.  **Enhancements**:
    * Applied chunk deduplication.
    * Added repetition penalty and max token limits to reduce hallucination.

## 📊 Key Results / Observations

-   Bot responded accurately to questions like "What is AI?" and "What are the ethical issues in AI?" based on the text corpus.
-   The bot provided explanations for "types of AI" based on the text corpus, though the output might show some repetition depending on the model's generation.
-   Repetition and hallucination were reduced by tuning the generation pipeline.
-   This setup worked fully offline (except for initial model download) and was free to use.

## 📌 Final Summary / Insights

-   ✅ Bot can now retrieve accurate AI-related responses from your `.txt` corpus.
-   ✅ Successfully deployed a **zero-cost retrieval-augmented chatbot** using HuggingFace and LangChain.
-   ✅ No need for OpenAI or paid APIs—everything runs locally and freely.

### 🚀 Deployment Instructions

To deploy and run the chatbot via **Streamlit**, follow these steps:

1.  Make sure you have the required packages installed:

    ```bash
    pip install langchain faiss-cpu transformers sentence-transformers streamlit
    ```

2.  Save your chatbot code in a file named `streamlit_chatbot.py`.

3.  In your terminal or Anaconda prompt, run the following command:

    ```bash
    streamlit run streamlit_chatbot.py
    ```

4.  A browser window will open with the chatbot UI.

Make sure your `vector_db` folder (generated from your `.txt` file) is in the same directory as `streamlit_chatbot.py`.