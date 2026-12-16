const dashboardCanvas = document.getElementById("fraudChart");
if (dashboardCanvas && window.dashboardData) {
  new Chart(dashboardCanvas, {
    type: "bar",
    data: {
      labels: window.dashboardData.labels,
      datasets: [
        { label: "Genuine", data: window.dashboardData.genuine, backgroundColor: "#397cf3", borderRadius: 5 },
        { label: "Fraud", data: window.dashboardData.fraud, backgroundColor: "#ea6a74", borderRadius: 5 }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } }, x: { grid: { display: false } } } }
  });
}

const trendCanvas = document.getElementById("trendChart");
if (trendCanvas && window.reportData) {
  new Chart(trendCanvas, {
    type: "line",
    data: {
      labels: window.reportData.labels,
      datasets: [
        { label: "Analyzed", data: window.reportData.total, borderColor: "#397cf3", backgroundColor: "rgba(57,124,243,.08)", fill: true, tension: .35 },
        { label: "Fraud", data: window.reportData.fraud, borderColor: "#dc3545", backgroundColor: "rgba(220,53,69,.05)", fill: true, tension: .35 }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } }
  });
}

const analysisForm = document.getElementById("analysisForm");
if (analysisForm) {
  const timeInput = analysisForm.querySelector('[name="transaction_time"]');
  if (timeInput) {
    const now = new Date();
    const local = new Date(now.getTime() - now.getTimezoneOffset() * 60000).toISOString().slice(0,16);
    timeInput.value = local;
  }
  analysisForm.addEventListener("submit", async (event) => {
    event.preventEventDefault = true;
    event.preventDefault();
    const errorBox = document.getElementById("analysisError");
    const loading = document.getElementById("analysisLoading");
    errorBox.classList.add("hidden");
    loading.classList.remove("hidden");
    try {
      const response = await fetch("/analyze", { method: "POST", body: new FormData(analysisForm) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Analysis failed.");
      window.location.href = `/result/${data.transaction_db_id}`;
    } catch (error) {
      loading.classList.add("hidden");
      errorBox.textContent = error.message;
      errorBox.classList.remove("hidden");
    }
  });
}
