const form = document.getElementById("inspect-form");
const fileInput = document.getElementById("image-input");
const fileLabel = document.getElementById("file-label");
const errorBox = document.getElementById("error-box");
const resultSection = document.getElementById("result-section");

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) {
    fileLabel.textContent = fileInput.files[0].name;
  } else {
    fileLabel.textContent = "Choose an image or drag & drop here";
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.classList.add("hidden");

  if (!fileInput.files.length) {
    errorBox.textContent = "Please select an image file to inspect.";
    errorBox.classList.remove("hidden");
    return;
  }

  const formData = new FormData();
  formData.append("image", fileInput.files[0]);

  try {
    const response = await fetch("/api/inspect", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Inspection failed.");
    }

    renderResult(data);
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
  }
});

function renderResult(data) {
  resultSection.classList.remove("hidden");
  document.getElementById("inspection-meta").textContent =
    `ID: ${data.inspection_id} • ${data.timestamp_utc}`;
  document.getElementById("produce-type").textContent = data.produce_type;
  document.getElementById("predicted-class").textContent = data.predicted_class;

  const pct = (data.confidence * 100).toFixed(2) + "%";
  document.getElementById("confidence-value").textContent = pct;
  document.getElementById("confidence-bar").style.width = pct;

  const badge = document.getElementById("freshness-badge");
  badge.textContent = data.freshness;
  badge.className = "status-badge " + (data.freshness === "Fresh" ? "status-fresh" : "status-rotten");

  document.getElementById("original-preview").src = data.original_url;
  document.getElementById("gradcam-preview").src = data.gradcam_url;

  const list = document.getElementById("top-preds-list");
  list.innerHTML = "";
  for (const item of data.top_predictions || []) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${item.label}</span><strong>${(item.confidence * 100).toFixed(2)}%</strong>`;
    list.appendChild(li);
  }

  document.getElementById("download-pdf").href = data.pdf_url;
  document.getElementById("download-csv").href = data.csv_url;
}
