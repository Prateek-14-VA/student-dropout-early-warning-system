function toggleSidebar() {
  const sidebar = document.getElementById("appSidebar");
  if (sidebar) {
    sidebar.classList.toggle("show");
  }
}

function renderAdminCharts(payload) {
  if (!payload || typeof Plotly === "undefined") return;

  const baseLayout = {
    margin: { t: 20, r: 20, b: 40, l: 45 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, Segoe UI, sans-serif", size: 12, color: "#334155" },
  };
  const config = { responsive: true, displayModeBar: false };

  // 1. Student Dropout Risk Distribution (Donut)
  if (document.getElementById("chartRiskDist")) {
    Plotly.newPlot(
      "chartRiskDist",
      [
        {
          labels: payload.risk_distribution.labels,
          values: payload.risk_distribution.values,
          type: "pie",
          hole: 0.52,
          marker: { colors: ["#dc2626", "#f59e0b", "#16a34a"] },
          textinfo: "label+percent",
        },
      ],
      { ...baseLayout, showlegend: true, legend: { orientation: "h", y: -0.15 } },
      config
    );
  }

  // 2. Predicted Student Outcomes (Bar)
  if (document.getElementById("chartOutcomes")) {
    Plotly.newPlot(
      "chartOutcomes",
      [
        {
          x: payload.predicted_outcomes.labels,
          y: payload.predicted_outcomes.values,
          type: "bar",
          marker: { color: ["#dc2626", "#2563eb", "#059669"], borderRadius: 6 },
          text: payload.predicted_outcomes.values,
          textposition: "auto",
        },
      ],
      { ...baseLayout, yaxis: { title: "Students" } },
      config
    );
  }

  // 3. Admission vs Semester-1 Stage Average Risk Comparison
  if (document.getElementById("chartStageCompare")) {
    Plotly.newPlot(
      "chartStageCompare",
      [
        {
          x: payload.stage_comparison.labels,
          y: payload.stage_comparison.values,
          type: "bar",
          width: 0.45,
          marker: { color: ["#64748b", "#1d4ed8"] },
          text: payload.stage_comparison.values.map((v) => v + "%"),
          textposition: "auto",
        },
      ],
      { ...baseLayout, yaxis: { title: "Avg Dropout Risk (%)", range: [0, 100] } },
      config
    );
  }

  // 4. Intervention Tracking Status
  if (document.getElementById("chartInterventions")) {
    Plotly.newPlot(
      "chartInterventions",
      [
        {
          x: payload.intervention_status.labels,
          y: payload.intervention_status.values,
          type: "bar",
          marker: { color: ["#f59e0b", "#0284c7", "#16a34a", "#dc2626"] },
          text: payload.intervention_status.values,
          textposition: "auto",
        },
      ],
      { ...baseLayout, yaxis: { title: "Action Items" } },
      config
    );
  }
}

function renderShapWaterfall(factors, baseValue) {
  const container = document.getElementById("shapIndividualChart");
  if (!container || typeof Plotly === "undefined" || !factors || factors.length === 0) return;

  const reversed = [...factors].reverse();
  const yLabels = reversed.map((f) => f.display_name + " (" + f.readable_value + ")");
  const xVals = reversed.map((f) => f.shap_value);
  const barColors = xVals.map((v) => (v > 0 ? "#dc2626" : "#16a34a"));

  Plotly.newPlot(
    "shapIndividualChart",
    [
      {
        type: "bar",
        orientation: "h",
        y: yLabels,
        x: xVals,
        marker: { color: barColors },
        text: xVals.map((v) => (v > 0 ? "+" + v.toFixed(4) : v.toFixed(4))),
        textposition: "outside",
      },
    ],
    {
      margin: { t: 25, r: 65, b: 45, l: 250 },
      xaxis: {
        title: "SHAP Contribution to Dropout Risk (Red = Increases Risk, Green = Decreases Risk)",
        zeroline: true,
        zerolinewidth: 2,
        zerolinecolor: "#334155",
      },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, Segoe UI, sans-serif", size: 12 },
    },
    { responsive: true, displayModeBar: false }
  );
}
