from langchain_community.retrievers import PineconeHybridSearchRetriever
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from pinecone_text.sparse import BM25Encoder
from langchain.text_splitter import RecursiveCharacterTextSplitter


class HybridSearchRetriever:
    def __init__(self, api_key, index_name):
        if not api_key:
            raise ValueError("api_key must not be null")
        if not index_name:
            raise ValueError("index_name must not be null")
        self.api_key = api_key
        self.index_name = index_name
        self.pc = self.initialize_pinecone()
        self.index = self.create_index()
        self.embeddings = self.initialize_embeddings()
        self.bm25_encoder = self.initialize_bm25_encoder()
        self.retriever = PineconeHybridSearchRetriever(
            embeddings=self.embeddings, sparse_encoder=self.bm25_encoder, index=self.index
        )


        '''  Initialize the retriever with the embeddings and BM25 encoder. '''
    def initialize_pinecone(self):
        try:
            pc = Pinecone(api_key=self.api_key)
            return pc
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Pinecone: {e}")

    def create_index(self):
        try:
            if self.index_name not in self.pc.list_indexes().names():
                self.pc.create_index(
                    name=self.index_name,
                    dimension=384,
                    metric="dotproduct",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
            return self.pc.Index(self.index_name)
        except Exception as e:
            raise RuntimeError(f"Failed to create Pinecone index: {e}")

    def initialize_embeddings(self):
        load_dotenv()
        os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACE_API_KEY")
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    def initialize_bm25_encoder(self):
        return BM25Encoder().default()
    

    '''    Add methods to interact with the retriever  '''

    def add_texts(self, texts):
        
        '''
        Adds a list of text documents to the retriever after splitting them into chunks.

        Parameters
        ----------
        texts : list of str
            The text documents to add.

        Returns
        -------
        None
        '''
        # Initialize a text splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,  
            chunk_overlap=50 
        )

        # Split each document into chunks
        for text in texts:
            chunks = text_splitter.split_text(text)
            self.retriever.add_texts(chunks)

    def invoke_query(self, query):
        '''
        Invokes a query on the retriever.

        Parameters
        ----------
        query : str
            The query to invoke.

        Returns
        -------
        list of Document
            The results of the query.
        '''
        return self.retriever.invoke(query)

    def fit_bm25(self, sentences):
        '''
        Fits the BM25 encoder to the given sentences.

        Parameters
        ----------
        sentences : list of str
            The sentences to fit the BM25 encoder to.

        Returns
        -------
        None
        '''
        self.bm25_encoder.fit(sentences)