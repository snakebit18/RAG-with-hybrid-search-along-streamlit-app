# Hybrid Search with Streamlit

This project implements a hybrid search application using Streamlit, integrating Pinecone for vector storage and BM25 for sparse retrieval. The application allows users to input queries and receive relevant results based on a combination of semantic and keyword-based search.

## Project Structure

```
streamlit-hybrid-search
├── src
│   ├── app.py          # Main entry point for the Streamlit application
│   ├── retriever.py    # Implementation of the PineconeHybridSearchRetriever
│   └── utils.py        # Utility functions for environment setup and preprocessing
├── requirements.txt     # List of dependencies for the project
└── README.md            # Documentation for the project
```

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd streamlit-hybrid-search
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**
   Ensure you have the necessary API keys and tokens set in your environment. You can create a `.env` file in the root directory with the following content:
   ```
   HF_TOKEN=<your_huggingface_token>
   PINECONE_API_KEY=<your_pinecone_api_key>
   ```

## Usage

To run the Streamlit application, execute the following command in your terminal:

```bash
streamlit run src/app.py
```

Once the application is running, you can access it in your web browser at `http://localhost:8501`.

## Features

- **Hybrid Search:** Combines semantic search using embeddings with keyword-based search using BM25.
- **User-Friendly Interface:** Built with Streamlit for easy interaction and visualization of results.
- **Customizable:** Easily modify the retriever and embedding models as needed.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.