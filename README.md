# Face-Based-KYC-Verification-System-using-ArcFace-FAISS
A production-style Face KYC (Know Your Customer) verification system built using deep learning face embeddings and FAISS vector search to identify identities in milliseconds.

The system generates 512-dimensional facial embeddings using ArcFace and performs high-speed similarity search with FAISS, enabling scalable identity verification from thousands to millions of users.

This project simulates how modern fintech and biometric authentication systems operate in production environments.

🚀 Key Features

✅ Deep Learning Face Recognition using InsightFace (ArcFace – Buffalo model)

✅ 512-Dimensional Face Embeddings for robust identity representation

✅ High-Speed Vector Search using FAISS

✅ Cosine Similarity Matching for accurate identity comparison

✅ FastAPI Backend for real-time verification APIs

✅ React Frontend for uploading and verifying faces

✅ Scalable Design capable of handling millions of users

✅ Explainable & Auditable Pipeline

🧠 System Architecture

Face Image
↓
Face Detection & Alignment (InsightFace)
↓
Deep CNN (ArcFace Model)
↓
512-D Face Embedding
↓
FAISS Vector Index
↓
Cosine Similarity Search
↓
Identity Verification API
↓
Frontend Result Display

🏗️ Tech Stack
🔹 AI / Deep Learning

InsightFace (ArcFace / Buffalo Model)

ONNX Runtime

Face Embeddings (512-D vectors)

🔹 Vector Search

FAISS (Facebook AI Similarity Search)

Approximate Nearest Neighbor Search

IVF Indexing

🔹 Backend

FastAPI

Python

🔹 Frontend

React.js

Axios

🔹 Libraries

OpenCV

NumPy

Pandas

🔹 Tools

Git

GitHub

🧬 Face Embedding Algorithm (ArcFace)

1️⃣ The system detects and aligns a face from the image.

2️⃣ The aligned face is passed through a deep CNN based on ResNet architecture.

3️⃣ The network outputs a 512-dimensional embedding vector.

4️⃣ The vector represents semantic facial features rather than raw pixels.

5️⃣ All embeddings are L2 normalized before similarity comparison.

These embeddings are trained on millions of faces, enabling robust identity recognition.

📏 Why Cosine Similarity?

Cosine similarity compares the direction between vectors instead of magnitude, which is ideal for normalized embeddings.

Formula:

cos(A,B) = (A · B) / (||A|| ||B||)

Range:

1 → identical faces

0 → unrelated

-1 → opposite vectors

Since face embeddings are normalized, cosine similarity works extremely well for biometric matching.

⚡ Why FAISS? (Scalability)

Brute force search becomes extremely slow at large scale.

Dataset Size	Brute Force	FAISS
10K faces	Fast	Very fast
1M faces	Slow	Fast
10M+ faces	Impractical	Scalable
FAISS IVF Strategy

FAISS uses clustering to reduce search space:

1️⃣ Embeddings are divided into nlist clusters

2️⃣ Each cluster has a centroid

3️⃣ During search, only nprobe nearest clusters are scanned

This reduces comparisons from millions → thousands.

Result:

⚡ Millisecond-level identity search

🔧 Important FAISS Parameters

nlist
Number of clusters in the index.

nprobe
Number of clusters searched during query.

Higher nprobe → better accuracy but slightly slower.

Lower nprobe → faster search but lower recall.

This allows speed vs accuracy tradeoff used in real production systems.

▶️ Execution Flow
1️⃣ Preprocess Document Faces
python doc_preprocess.py

This extracts embeddings and stores them.

2️⃣ Start FastAPI Server
uvicorn main:app --reload

API available at:

http://127.0.0.1:8000
3️⃣ Start React Frontend
npm start

Upload a face image and verify identity.

🌐 API Endpoint
POST /verify

Uploads an image and returns the closest identity matches.

Example response:

{
  "status": "success",
  "top_matches": [
    {
      "person": "John Doe",
      "document": "passport",
      "similarity": 0.91
    }
  ]
}
📊 Explainability & Reporting

The system records important verification metadata:

Face embeddings

Cluster assignments

Similarity scores

Matched identities

Stored in:

faiss_cluster_report.json

This makes the system auditable and transparent, which is important for fintech compliance systems.

🏦 Real-World Use Cases

✔ Bank & Fintech KYC verification
✔ Fraud detection systems
✔ User onboarding platforms
✔ Biometric authentication
✔ Access control systems
✔ Large-scale biometric identity databases

📈 Scalability

The system is designed to scale easily.

Supports millions of embeddings

FAISS index can be saved and reloaded

New users can be added incrementally

Suitable for large biometric systems

🧑‍💻 Author

Kushal Kadyan

AI / ML Engineer (Internship Project)

Focus Areas:

Face Recognition

FAISS Vector Search

Scalable AI Systems

ML Deployment
📜 License

The proposed project is an educational and research project.
The application in commerce must be in line with the biometric and data protection laws.
