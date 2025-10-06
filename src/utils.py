def load_env_variables():
    import os
    from dotenv import load_dotenv
    load_dotenv()
    hf_key = os.getenv("HUGGINGFACE_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    if not hf_key or not pinecone_key or not groq_key:
        raise RuntimeError("Environment variables for API keys are missing.")
    return hf_key, pinecone_key, groq_key

def initialize_pinecone(api_key, index_name):
    from pinecone import Pinecone, ServerlessSpec
    try:
        pc = Pinecone(api_key=api_key)
        if index_name not in pc.list_indexes().names():
            pc.create_index(
                name=index_name,
                dimension=384,
                metric="dotproduct",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        return pc.Index(index_name)
    except Exception as e:
        raise RuntimeError(f"Failed to initialize Pinecone: {e}")