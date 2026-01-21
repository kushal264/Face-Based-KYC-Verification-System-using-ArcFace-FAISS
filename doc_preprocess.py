
import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

DOC_FOLDER = "documents"
SAVE_PATH = "embeddings/doc_embeddings.npy"

os.makedirs("embeddings", exist_ok=True)

# Initialize InsightFace
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=-1, det_size=(640, 640))

doc_db = []

for file in os.listdir(DOC_FOLDER):
    if not file.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(DOC_FOLDER, file)
    img = cv2.imread(img_path)

    if img is None:
        continue

    faces = app.get(img)
    if not faces:
        continue

    # Pick largest face
    face = max(
        faces,
        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
    )

    # Normalize embedding
    embedding = face.embedding.astype("float32")
    embedding /= np.linalg.norm(embedding)

    person = file.split("_")[0].upper()
    doc_type = file.split("_")[1].split(".")[0].lower()

    doc_db.append({
        "person": person,
        "document": doc_type,
        "embedding": embedding
    })

np.save(SAVE_PATH, doc_db)
print("✅ Document embeddings saved successfully")
