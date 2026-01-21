import cv2
import numpy as np
import faiss
import json
import pandas as pd
from insightface.app import FaceAnalysis

# =========================
# CONFIGURATION
# =========================
EMBEDDING_PATH = "embeddings/doc_embeddings.npy"
LIVE_IMAGE = "live_face.jpg"

EMBEDDING_DIM = 512
TOP_K = 3
THRESHOLD = 0.35

# =========================
# LOAD DOCUMENT EMBEDDINGS
# =========================
doc_db = np.load(EMBEDDING_PATH, allow_pickle=True)

embeddings = []
metadata = []

for entry in doc_db:
    embeddings.append(entry["embedding"])
    metadata.append({
        "person": entry["person"],
        "document": entry["document"]
    })

embeddings = np.array(embeddings, dtype="float32")

if embeddings.shape[0] == 0:
    raise RuntimeError("No document embeddings found. Run doc_preprocess.py first.")

# Normalize embeddings for cosine similarity
faiss.normalize_L2(embeddings)

# =========================
# BUILD FAISS IVF INDEX
# =========================
num_embeddings = embeddings.shape[0]

NLIST = max(1, int(np.sqrt(num_embeddings)))
NPROBE = max(1, NLIST // 2)

print(f"[INFO] Using IVF params → nlist={NLIST}, nprobe={NPROBE}")

quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
index = faiss.IndexIVFFlat(
    quantizer,
    EMBEDDING_DIM,
    NLIST,
    faiss.METRIC_INNER_PRODUCT
)

print("[INFO] Training IVF index...")
index.train(embeddings)
index.add(embeddings)
index.nprobe = NPROBE

print(f"[INFO] IVF index ready with {index.ntotal} embeddings")

# =========================
# EXTRACT CENTROIDS (WINDOWS-SAFE)
# =========================
quantizer = faiss.downcast_index(index.quantizer)

xb_ptr = quantizer.get_xb()
num_centroids = index.nlist

centroids = faiss.rev_swig_ptr(
    xb_ptr,
    num_centroids * EMBEDDING_DIM
).reshape(num_centroids, EMBEDDING_DIM)

# =========================
# DOCUMENT → CLUSTER ASSIGNMENT
# =========================
cluster_ids = index.assign(embeddings, 1)
cluster_ids = cluster_ids.reshape(-1)


# =========================
# LOAD FACE MODEL
# =========================
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=-1, det_size=(640, 640))

# =========================
# EXTRACT LIVE FACE EMBEDDING
# =========================
img = cv2.imread(LIVE_IMAGE)
if img is None:
    raise RuntimeError("Live image not found. Run live_capture.py first.")

faces = app.get(img)
if not faces:
    print("No live face detected")
    exit()

face = max(
    faces,
    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
)

live_emb = face.embedding.astype("float32").reshape(1, -1)
faiss.normalize_L2(live_emb)

# =========================
# SHOW & SAVE LIVE EMBEDDING
# =========================
print("\n===== LIVE FACE EMBEDDING (512-D) =====")
print("Embedding shape:", live_emb.shape)
print(live_emb[0])
print("=====================================\n")

np.save("live_embedding.npy", live_emb[0])

df_live = pd.DataFrame(
    live_emb[0].reshape(1, -1),
    columns=[f"emb_{i}" for i in range(512)]
)
df_live.to_csv("live_embedding.csv", index=False)

# =========================
# FAISS SEARCH
# =========================
scores, indices = index.search(live_emb, TOP_K)

# Identify searched clusters
_, probed_clusters = index.quantizer.search(live_emb, index.nprobe)
searched_clusters = probed_clusters[0].tolist()

# =========================
# PROCESS MATCH RESULTS
# =========================
matches = {}

for score, idx in zip(scores[0], indices[0]):
    if idx < 0 or score < THRESHOLD:
        continue

    person = metadata[idx]["person"]
    doc = metadata[idx]["document"]

    matches.setdefault(person, []).append((doc, score))

if not matches:
    print("No match found")
    exit()

best_person = max(
    matches,
    key=lambda p: max(s for _, s in matches[p])
)

print(f"\nMATCH FOUND: {best_person}\n")
for doc, s in matches[best_person]:
    print(f"{doc.upper()} → {s * 100:.2f}%")

# =========================
# SAVE FULL FAISS CLUSTER REPORT
# =========================
report = {
    "faiss_info": {
        "embedding_dim": EMBEDDING_DIM,
        "total_documents": len(embeddings),
        "num_clusters": index.nlist,
        "nprobe": index.nprobe
    },
    "centroids": {
        f"cluster_{i}": centroids[i].tolist()
        for i in range(index.nlist)
    },
    "documents": [],
    "live_verification": {
        "searched_clusters": searched_clusters,
        "matched_person": best_person,
        "matches": []
    }
}

for i, entry in enumerate(metadata):
    report["documents"].append({
        "person": entry["person"],
        "document": entry["document"],
        "cluster_id": int(cluster_ids[i]),
        "embedding": embeddings[i].tolist()
    })

for doc, score in matches[best_person]:
    report["live_verification"]["matches"].append({
        "document": doc,
        "similarity": float(score)
    })

with open("faiss_cluster_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n✅ FAISS cluster report saved as faiss_cluster_report.json")

