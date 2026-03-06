from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import faiss
from insightface.app import FaceAnalysis

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load embeddings
doc_db = np.load("embeddings/doc_embeddings.npy", allow_pickle=True)

embeddings = np.array([e["embedding"] for e in doc_db], dtype="float32")
faiss.normalize_L2(embeddings)

index = faiss.IndexFlatIP(512)
index.add(embeddings)

metadata = doc_db

# Load model
face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=-1)

@app.post("/verify")
async def verify_face(file: UploadFile = File(...)):

    contents = await file.read()
    np_img = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

    faces = face_app.get(img)

    if not faces:
        return {"status": "No face detected"}

    face = faces[0]
    emb = face.embedding.astype("float32").reshape(1, -1)
    faiss.normalize_L2(emb)

    scores, indices = index.search(emb, 2)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue

        results.append({
            "person": metadata[idx]["person"],
            "document": metadata[idx]["document"],
            "similarity": float(score)
        })

    return {
        "status": "success",
        "top_matches": results
    }
@app.get("/")
def root():
    return {"message": "Face KYC API Running Successfully"}