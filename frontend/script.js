document.getElementById("form").onsubmit = async function(e) {

    e.preventDefault();

    let response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            study_hours: Number(document.getElementById("study_hours").value),
            mock_score: Number(document.getElementById("mock_score").value),
            revision_hours: Number(document.getElementById("revision_hours").value),
            attendance: Number(document.getElementById("attendance").value),
            sleep_hours: Number(document.getElementById("sleep_hours").value),
            practice_tests: Number(document.getElementById("practice_tests").value),
            stress_level: Number(document.getElementById("stress_level").value)
        })
    });

    let data = await response.json();

    if (!response.ok || data.error) {
        throw new Error(data.error || "Prediction failed");
    }

    const weakAreas = Array.isArray(data.weak_areas) ? data.weak_areas : [];
    const studyTips = Array.isArray(data.study_tips) ? data.study_tips : [];

    document.getElementById("result").innerHTML = `
        <div class="result-card">
            <h2>Prediction Result</h2>
            <p><strong>Performance:</strong> ${data.prediction ?? "N/A"}</p>
            <p><strong>Performance Score:</strong> ${data.performance_score ?? "N/A"}/100</p>
            <p><strong>Success Probability:</strong> ${data.success_probability ?? "N/A"}%</p>
            <p><strong>Weak Areas:</strong></p>
            <ul>${weakAreas.map(area => `<li>${area}</li>`).join("") || "<li>No weak areas available</li>"}</ul>
            <p><strong>Study Tips:</strong></p>
            <ul>${studyTips.map(tip => `<li>${tip}</li>`).join("") || "<li>No study tips available</li>"}</ul>
            <p><strong>Recommendation:</strong> ${data.recommendation ?? "No recommendation available"}</p>
        </div>
    `;
};
