# Face-Based-KYC-Verification-System-using-ArcFace-FAISS
This project deploys a single, explainable, and industry-consistent face-based KYC (Know Your Customer) deployment based on deep learning face embeddings and FAISS (Facebook AI Similarity Search). to identify large-scale identities in seconds.

It is meant to be efficient with small datasets through to crore-scale users and is based on similar practices as other real-world fintech and biometric systems.

🚀 Key Features

✅ Face recognition and embedding with InsightFace (Buffalo model - ArcFace)

✅ 512-D face representation with strong identity representation.

✅ Fast search of similarities with the FAISS IVF indexing.

✅ Face matching using the cosine similarity.

✅ Explainable clustering (centroids, clusters, searched partitions)

✅ Scalable (millions to crores of users) in design.

✅ Auditable and reportable embeddings and reports.

Thought Processes System Architecture.
Face Image
   ↓
Face Recognition (CNN)
   ↓
ArcFace (Buffalo Model)
   ↓
512-D Face Embedding
   ↓
FAISS IVF Index (Clusters + Centroids)
   ↓
Cosine Similarity Matching
   ↓
Identity Verification

📦 Technologies Used
🔹 Deep Learning

InsightFace (Buffalo model)

Face recognition based on ArcFace.

Embeds vectors of 512-dimensional vectors.

Accuracy and strength in the industry.

🔹 Vector Search

FAISS (Facebook AI Similarity Search)

IVF (Inverted File Index)

Search in Efficient Approximate Nearest Neighbor (ANN)

Optimized to handle high volume data (millions+ vectors)

🔹 Similarity Metric

Cosine Similarity

Compare embeddings Angularity. Compare between two or more embeddings.

Unscaled and suited to normalized face vectors.

🔹 Libraries

Python

OpenCV

NumPy

Pandas

FAISS

InsightFace

ONNX Runtime

🧬 The Algorithms of Face Embeddings (ArcFace / Buffalo)

The image is also detected and aligned with face.

A deep CNN (arcface based on ResNet) passes the Image.

Network returns a 512 D floating point vector.

Every dimension denotes a studied facial feature.

Embedding Cosine similarity is L2-normalized.

These embeddings are not raw pixels, they are semantic face representations which have been trained on millions of faces.

🔍 Why Cosine Similarity?

Cosine similarity compares the direction and not the magnitude of two embeddings.

cosine_similarity

cosine_similarity(A,B)=
∣∣A∣∣⋅∣∣B∣∣
A⋅B
	​
Range: [-1, 1]

Increased value = increased similarity.

Mostly used with normalized embeddings (this project applies it).

⚡ Why FAISS? (Scalability Explained)

At scale, brutality comparison is infeasible.

Dataset size	Brute force	FAISS IVF.
10k faces	OK	Very fast
1M faces	Slow	Fast
10M+ challenges	Unattainable	Realistic.
FAISS IVF Strategy:

Embeddings in clusters are nlisted into nlist clusters.

Each cluster has a centroid

In search, nprobe closest clusters are searched.

Cuts down computation of millions to thousands.

This empowers millisecond scale search even of crore scale data.

🔧 Important FAISS Parameters

nlist → Number of clusters

nprobe Number of clusters probed during query.

Increased nprobe = increased accuracy at a cost of slightly slower.

Reduce nprobe, decrease recall, a little.

This enables speed vs accuracy tradeoff which is precisely the way production systems operate.

📁 Project Structure
├── doc_postprocess.py          # Mitigate misclassifications in document images
├── live_detect.py                  # Live face image detectors.
├── check.py                # FAISS-based checking and reporting.
├── embeddings/
|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>|human|>
└── live embedding.npy       # Live face embedding
└── live_embedding.npy     # 512-D embedding in CSV format.
├── faiss_cluster_report.json# Explainable clustering report
└── README.md

▶️ Execution Flow
1) Preprocess Documents (one time)
python doc_preprocess.py

2️⃣ Capture Live Face
python live_capture.py

3️⃣ Verify Identity
python verify.py

📊 Explainability & Reporting

The system generates:

Cluster centroids (512-D)

Document cluster assignments.

Clusters checked in the verification.

Final similarity scores

All stored in:

faiss_cluster_report.json


This turns the system into a system that can be audited and made transparent, which can be used in compliance use-cases.

🏦 Real-World Use Cases

Banks/fintechs KYC validation.

Identity matching and fraud detection.

User onboarding systems

authentication Access control

Massive Biometric databases.

Scalability: Scale can be extended ad hoc; Production Readiness: Scale can be grown with minimal limit.

Allows adding of users in a linear manner.

Index may be saved and reloaded.

Crores of users, millions of users.

Fits real-life biometric designs.

🧑‍💻 Author

Kushal Kadyan
AI / ML Engineer (Internship Project)
Concentrating on: Face Recognition · FAISS · Scalable AI Systems.

📜 License

The proposed project is an educational and research project.
The application in commerce must be in line with the biometric and data protection laws.
