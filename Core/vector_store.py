import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Use a dedicated embedding model (approx 80MB vs 40GB)
# 'all-MiniLM-L6-v2' is fast and accurate for YouTube transcripts
EMBED_MODEL = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
BASE_CHROMA_PATH = "./data/chroma_db"

def create_memory(documents):
    # 1. Unique folder logic (Excellent fix for WinError 32!)
    video_id = "default_collection"
    if documents:
        source_url = documents[0].metadata.get("source", "")
        # Robust split to handle various URL formats
        if "v=" in source_url:
            video_id = source_url.split("v=")[-1].split("&")[0] 
        else:
            video_id = "default"

    video_path = os.path.join(BASE_CHROMA_PATH, video_id)

    # 2. Split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    # 3. Create Vector Store
    # Chroma will now create the sub-folder automatically
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=EMBED_MODEL,
        persist_directory=video_path
    )
    
    return vector_db