# precompute_embeddings.py
# ============================================================
# ONE-TIME SCRIPT — Run this once to pre-compute and save
# all knowledge base embeddings to disk.
#
# After running this, System B will load from disk on startup
# instead of calling the OpenAI embeddings API every time.
#
# Run with:  python precompute_embeddings.py
# ============================================================

import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Connect to OpenAI ──────────────────────────────────────
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# ── Storage lists ──────────────────────────────────────────
kb_documents = []   # will hold the raw text of each document
kb_metadatas = []   # will hold filename and layer info
kb_embeddings = []  # will hold the embedding vector for each document

# ── Folder paths ───────────────────────────────────────────
base_path = "knowledge_base"

layers = {
    "layer1": os.path.join(base_path, "layer1"),
    "layer2": os.path.join(base_path, "layer2"),
    "layer3": os.path.join(base_path, "layer3")
}

# ── Loop through every document and embed it ───────────────
print("Starting embedding process...")
print("=" * 50)

total_docs = 0

for layer_name, layer_path in layers.items():

    # Get all .txt files in this layer folder, sorted alphabetically
    files = sorted([f for f in os.listdir(layer_path) if f.endswith(".txt")])

    print(f"\n📁 Processing {layer_name} — {len(files)} documents found")

    for filename in files:
        file_path = os.path.join(layer_path, filename)

        # Read the document text
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Call OpenAI embeddings API — this is the API call we are saving
        print(f"  Embedding: {filename}...")
        embedding_response = client.embeddings.create(
            model="text-embedding-3-small",
            input=content
        )
        embedding = embedding_response.data[0].embedding

        # Store everything in our lists
        kb_documents.append(content)
        kb_metadatas.append({
            "layer": layer_name,
            "filename": filename,
            "source": file_path
        })
        kb_embeddings.append(embedding)

        total_docs += 1
        print(f"  ✅ Done: {filename}")

print("\n" + "=" * 50)
print(f"All {total_docs} documents embedded successfully.")

# ── Convert embeddings list to numpy array ─────────────────
# numpy needs a proper array, not a plain Python list
embedding_matrix = np.array(kb_embeddings, dtype=np.float32)

# ── Save all three arrays to disk ─────────────────────────
# np.save() writes a .npy file — a fast, compact numpy format

print("\nSaving files to disk...")

# Save the embedding vectors
np.save("kb_embeddings.npy", embedding_matrix)
print("  ✅ Saved: kb_embeddings.npy")

# Save the document texts as a numpy object array
np.save("kb_documents.npy", np.array(kb_documents, dtype=object))
print("  ✅ Saved: kb_documents.npy")

# Save the metadata dicts as a numpy object array
np.save("kb_metadatas.npy", np.array(kb_metadatas, dtype=object))
print("  ✅ Saved: kb_metadatas.npy")

print("\n" + "=" * 50)
print("Pre-computation complete.")
print("Three files saved in your project folder:")
print("  → kb_embeddings.npy")
print("  → kb_documents.npy")
print("  → kb_metadatas.npy")
print("\nSystem B will now load from these files on startup.")
print("You do NOT need to run this script again unless you")
print("add or change documents in your knowledge base.")
print("=" * 50)