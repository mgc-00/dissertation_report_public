# load_knowledge_base.py
# ============================================================
# STAGE 2 — Load Knowledge Base into ChromaDB
#
# What this script does:
# 1. Reads all 25 .txt files from the knowledge_base folder
# 2. Sends each document to OpenAI to create a vector embedding
# 3. Stores each document + its vector in ChromaDB
#
# Run this script ONCE.
# After it finishes, ChromaDB will be ready for System B.
# ============================================================

import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# ============================================================
# STEP 1 — Load your API key from the .env file
# ============================================================
# This is the same as System A — loads OPENAI_API_KEY
# from your .env file so we never hardcode the key.

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ============================================================
# STEP 2 — Set up ChromaDB
# ============================================================
# ChromaDB is a local vector database.
# PersistentClient means the data is SAVED to disk —
# it will still be there the next time you run System B.
# The path "chroma_db" is a folder that ChromaDB will
# create automatically inside your dissertation_project folder.

print("Setting up ChromaDB...")

chroma_client = chromadb.PersistentClient(path="chroma_db")

# ============================================================
# STEP 3 — Create a Collection
# ============================================================
# A collection in ChromaDB is like a table in a regular database.
# All 25 documents will be stored in one collection.
#
# get_or_create_collection means:
# - If the collection already exists → use it
# - If it does not exist yet → create it
# This prevents errors if you run the script more than once.

collection = chroma_client.get_or_create_collection(
    name="esl_knowledge_base"
)

# ============================================================
# STEP 4 — Define a Function to Create Embeddings
# ============================================================
# An embedding is a list of numbers that represents the
# meaning of a piece of text. Similar texts will have
# similar numbers — this is how ChromaDB can find relevant
# documents when given a learner message.
#
# We use OpenAI's text-embedding-3-small model.
# It is fast, accurate, and very affordable.

def get_embedding(text):
    """
    Takes a string of text.
    Returns a list of numbers (the embedding vector).
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

# ============================================================
# STEP 5 — Define the Knowledge Base Folder Paths
# ============================================================
# This tells the script where to find the documents.
# os.path.join builds the correct file path for Windows.

base_path = "knowledge_base"

layers = {
    "layer1": os.path.join(base_path, "layer1"),
    "layer2": os.path.join(base_path, "layer2"),
    "layer3": os.path.join(base_path, "layer3")
}

# ============================================================
# STEP 6 — Read, Embed, and Store Each Document
# ============================================================
# This loop:
# 1. Goes through each layer folder
# 2. Finds every .txt file in that folder
# 3. Reads the text content
# 4. Creates an embedding (vector) for that text
# 5. Stores the document in ChromaDB with:
#    - The embedding (for searching)
#    - The full text (to retrieve later)
#    - Metadata (layer name, filename — useful for debugging)

print("Loading documents into ChromaDB...")
print("This may take a minute — each document is being embedded.")
print("=" * 55)

# Keep count of how many documents we process
document_count = 0

for layer_name, layer_path in layers.items():

    # Get a list of all .txt files in this layer folder
    files = [f for f in os.listdir(layer_path) if f.endswith(".txt")]

    # Sort the files so they load in order (01, 02, 03...)
    files.sort()

    for filename in files:

        # Build the full file path
        file_path = os.path.join(layer_path, filename)

        # Read the text content of the file
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Create a unique ID for this document
        # We use the filename without .txt as the ID
        doc_id = filename.replace(".txt", "")

        # Create the embedding vector for this document
        embedding = get_embedding(content)

        # Store the document in ChromaDB
        # add() stores:
        # - ids: unique identifier for this document
        # - embeddings: the vector representation
        # - documents: the full text (returned when retrieved)
        # - metadatas: extra information about the document
        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[{
                "layer": layer_name,
                "filename": filename,
                "source": file_path
            }]
        )

        document_count += 1
        print(f"  ✅ Loaded: {filename} ({layer_name})")

# ============================================================
# STEP 7 — Confirm Everything Loaded
# ============================================================

print("=" * 55)
print(f"Done! {document_count} documents loaded into ChromaDB.")
print(f"Collection name: esl_knowledge_base")
print(f"ChromaDB saved to: chroma_db/ folder")
print("")
print("You do not need to run this script again.")
print("System B will read from ChromaDB directly.")