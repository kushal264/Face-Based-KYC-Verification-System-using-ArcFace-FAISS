import React, { useState } from "react";
import axios from "axios";

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!file) {
      alert("Please select an image first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      setLoading(true);
      const response = await axios.post(
        "http://127.0.0.1:8000/verify",
        formData
      );
      setResult(response.data);
    } catch (error) {
      console.error(error);
      alert("Error verifying face.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ textAlign: "center", marginTop: "50px" }}>
      <h2>🔐 Face KYC Verification</h2>

      <form onSubmit={handleSubmit}>
        <input
          type="file"
          accept="image/*"
          onChange={(e) => setFile(e.target.files[0])}
        />
        <br /><br />
        <button type="submit">Verify</button>
      </form>

      {loading && <p>⏳ Processing...</p>}

      {result && result.status === "success" && (
        <div style={{ marginTop: "30px" }}>
          <h3>✅ Results</h3>
          {result.top_matches.map((match, index) => (
            <div key={index}>
              <p><strong>Person:</strong> {match.person}</p>
              <p><strong>Document:</strong> {match.document}</p>
              <p><strong>Similarity:</strong> {(match.similarity * 100).toFixed(2)}%</p>
              <hr />
            </div>
          ))}
        </div>
      )}

      {result && result.status !== "success" && (
        <p>❌ {result.status}</p>
      )}
    </div>
  );
}

export default App;