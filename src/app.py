import streamlit as st
from retriever import HybridSearchRetriever
from utils import load_env_variables
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
import PyPDF2 as pdf

def main():
    try:
        st.title("Hybrid Search Application with Groq LLM")
        
        # Load environment variables
        _, pinecone_key,groq_key = load_env_variables()

        # Initialize the retriever
        retriever = HybridSearchRetriever(api_key=pinecone_key, index_name="hybrid-search-langchain-pinecone")
        
        # Initialize the Groq LLM
        llm = ChatGroq(
            model_name="Gemma2-9b-It", 
            api_key=groq_key,
            max_tokens=512,
            temperature=0.1
        )

        # Define a prompt template
        prompt_template = PromptTemplate(
            input_variables=["context", 'input'],
            template="Given the following context:\n\n{context}\n\nAnswer the question: {input}"
        )

        # Create a StuffDocumentsChai
        stuff_chain = create_stuff_documents_chain(llm=llm, prompt=prompt_template)

        # Create a RetrieverChain
        retriever_chain = create_retrieval_chain(retriever=retriever.retriever, combine_docs_chain=stuff_chain)

        # Sidebar for file upload
        st.sidebar.header("Document Management")
        uploaded_file = st.sidebar.file_uploader("Upload a file to add to the index", type=["txt", "pdf"])
        try:
            if uploaded_file :
                # Check if the file is a PDF or text file
                if uploaded_file.name.endswith(".pdf"):
                    pdf_reader = pdf.PdfReader(uploaded_file)
                    file_content = " ".join(page.extract_text() for page in pdf_reader.pages)
                else:
                    file_content = uploaded_file.read().decode("utf-8")

                # Add file content to the index after splitting into chunks
                retriever.add_texts([file_content])
                st.sidebar.success("File content added to the index successfully!")
        except Exception as e:
            st.sidebar.error(f"Error processing file: {e}")
        


        # User input for search query
        query = st.text_input("Enter your search query:")
        
        if st.button("Search"):
            if query:
                # Use the retriever chain to get results
                results = retriever_chain.invoke({"input": query})
                st.write("Search Results:")
                st.write(results)
            else:
                st.warning("Please enter a query to search.")
    except Exception as e:
        st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()