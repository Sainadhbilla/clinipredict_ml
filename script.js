// Disease Prediction Web Application - Frontend Controller
document.addEventListener("DOMContentLoaded", () => {
    // Current state
    let currentDatasetKey = "diabetes";
    let chartROC = null;
    let chartComparison = null;
    let chartMetrics = null;
    let chartExplanation = null;

    // UI Elements
    const datasetSelectors = document.querySelectorAll(".dataset-btn");
    const datasetTitle = document.getElementById("dataset-title");
    const datasetDesc = document.getElementById("dataset-desc");
    const predictionForm = document.getElementById("prediction-form");
    const metricsTableBody = document.getElementById("metrics-table-body");
    const consensusRisk = document.getElementById("consensus-risk");
    const consensusStatus = document.getElementById("consensus-status");

    // Initialize the app
    init();

    function init() {
        setupDatasetSelectors();
        loadDataset(currentDatasetKey);
        setupFormListeners();
    }

    function setupDatasetSelectors() {
        datasetSelectors.forEach(btn => {
            btn.addEventListener("click", (e) => {
                datasetSelectors.forEach(b => b.classList.remove("active"));
                btn.classList.add("active");
                currentDatasetKey = btn.dataset.key;
                loadDataset(currentDatasetKey);
            });
        });
    }

    function loadDataset(key) {
        const dataset = MODELS_DATA[key];
        if (!dataset) return;

        // Update titles and descriptions
        datasetTitle.textContent = dataset.name;
        datasetDesc.textContent = dataset.description;

        // Render dynamic input fields
        renderFormInputs(dataset.feature_details);

        // Update metrics table
        renderMetricsTable(dataset.models);

        // Render charts
        renderROCChart(dataset.models);
        renderMetricsChart(dataset.models);

        // Trigger an initial prediction
        runPrediction();
    }

    function renderFormInputs(featureDetails) {
        predictionForm.innerHTML = "";
        
        // Group into a grid layout
        const grid = document.createElement("div");
        grid.className = "form-grid animate-fade-in";
        
        featureDetails.forEach(feat => {
            const group = document.createElement("div");
            group.className = "form-group";
            
            const label = document.createElement("label");
            label.setAttribute("for", `input-${feat.name}`);
            label.innerHTML = `${feat.label} <span class="help-icon" title="Range: [${feat.min ?? ''} - ${feat.max ?? ''}]">ⓘ</span>`;
            
            let inputElement;
            if (feat.type === "select") {
                inputElement = document.createElement("select");
                inputElement.id = `input-${feat.name}`;
                inputElement.className = "form-input-field";
                feat.options.forEach(opt => {
                    const option = document.createElement("option");
                    option.value = opt.value;
                    option.textContent = opt.label;
                    if (opt.value === feat.default) {
                        option.selected = true;
                    }
                    inputElement.appendChild(option);
                });
            } else {
                inputElement = document.createElement("input");
                inputElement.id = `input-${feat.name}`;
                inputElement.type = "number";
                inputElement.className = "form-input-field";
                inputElement.min = feat.min;
                inputElement.max = feat.max;
                inputElement.step = feat.step;
                inputElement.value = feat.default;
                
                // Real-time value validation styling
                inputElement.addEventListener("input", () => {
                    const val = parseFloat(inputElement.value);
                    if (val < feat.min || val > feat.max || isNaN(val)) {
                        inputElement.classList.add("input-invalid");
                    } else {
                        inputElement.classList.remove("input-invalid");
                    }
                });
            }
            
            group.appendChild(label);
            group.appendChild(inputElement);
            grid.appendChild(group);
        });
        
        predictionForm.appendChild(grid);
    }

    function renderMetricsTable(models) {
        metricsTableBody.innerHTML = "";
        
        const modelNames = {
            "logistic_regression": "Logistic Regression",
            "svm": "Support Vector Machine",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost / Gradient Boosting"
        };

        Object.keys(models).forEach(modelKey => {
            const model = models[modelKey];
            const row = document.createElement("tr");
            
            row.innerHTML = `
                <td class="font-semibold">${modelNames[modelKey] || modelKey}</td>
                <td>${(model.metrics.accuracy * 100).toFixed(1)}%</td>
                <td>${(model.metrics.precision * 100).toFixed(1)}%</td>
                <td>${(model.metrics.recall * 100).toFixed(1)}%</td>
                <td>${(model.metrics.f1 * 100).toFixed(1)}%</td>
                <td>${(model.metrics.roc_auc).toFixed(3)}</td>
            `;
            metricsTableBody.appendChild(row);
        });
    }

    function setupFormListeners() {
        // Run prediction dynamically as form values change
        predictionForm.addEventListener("input", debounce(runPrediction, 150));
        predictionForm.addEventListener("change", runPrediction);
        
        document.getElementById("btn-reset-form").addEventListener("click", () => {
            loadDataset(currentDatasetKey);
        });
    }

    // Debounce function to limit prediction triggers during sliding/typing
    function debounce(func, wait) {
        let timeout;
        return function(...args) {
            clearTimeout(timeout);
            timeout = setTimeout(() => func.apply(this, args), wait);
        };
    }

    function runPrediction() {
        const dataset = MODELS_DATA[currentDatasetKey];
        if (!dataset) return;

        // Gather raw inputs
        const rawInputs = [];
        let anyInvalid = false;
        
        dataset.features.forEach((featName) => {
            const inputField = document.getElementById(`input-${featName}`);
            if (inputField) {
                const val = parseFloat(inputField.value);
                rawInputs.push(isNaN(val) ? 0 : val);
                if (inputField.classList.contains("input-invalid")) {
                    anyInvalid = true;
                }
            }
        });

        // Show warning if input is invalid but proceed with calculation
        const errorBanner = document.getElementById("input-error-banner");
        if (anyInvalid) {
            errorBanner.classList.remove("hidden");
        } else {
            errorBanner.classList.add("hidden");
        }

        // 1. Scale inputs
        const scaledInputs = scaleFeatures(rawInputs, dataset.scaler);

        // 2. Compute probabilities across models
        const probs = {
            "Logistic Regression": predictLogisticRegression(scaledInputs, dataset.models.logistic_regression),
            "SVM (RBF Kernel)": predictSVM(scaledInputs, dataset.models.svm),
            "Random Forest": predictRandomForest(scaledInputs, dataset.models.random_forest),
            "XGBoost / GB": predictXGBoost(scaledInputs, dataset.models.xgboost)
        };

        // 3. Update gauge dials and risk percentages
        updateUIResults(probs);

        // 4. Update model comparative chart
        renderComparisonChart(probs);

        // 5. Compute and render feature explanations
        renderExplanationChart(scaledInputs, dataset.models.logistic_regression, dataset.features);
    }

    // ----------------------------------------------------
    // INFERENCE MATHEMATICS ENGINES
    // ----------------------------------------------------

    function scaleFeatures(raw, scaler) {
        return raw.map((val, i) => {
            const mean = scaler.mean[i];
            const std = scaler.scale[i];
            return std === 0 ? 0 : (val - mean) / std;
        });
    }

    function predictLogisticRegression(scaled, model) {
        let z = model.intercept[0];
        for (let i = 0; i < scaled.length; i++) {
            z += scaled[i] * model.coef[0][i];
        }
        return 1 / (1 + Math.exp(-z));
    }

    function predictSVM(scaled, model) {
        const sv = model.support_vectors;
        const dualCoef = model.dual_coef[0];
        const intercept = model.intercept[0];
        const gamma = model.gamma;
        const probA = model.probA;
        const probB = model.probB;

        let z = intercept;
        for (let i = 0; i < sv.length; i++) {
            let distSq = 0;
            for (let j = 0; j < scaled.length; j++) {
                distSq += (sv[i][j] - scaled[j]) ** 2;
            }
            z += dualCoef[i] * Math.exp(-gamma * distSq);
        }
        // Platt scaling calibration
        return 1 / (1 + Math.exp(probA * z + probB));
    }

    function evalDecisionTree(node, scaled) {
        if (node.leaf) {
            return node.value;
        }
        if (scaled[node.feature_idx] <= node.threshold) {
            return evalDecisionTree(node.left, scaled);
        } else {
            return evalDecisionTree(node.right, scaled);
        }
    }

    function predictRandomForest(scaled, model) {
        let sumProb = 0;
        for (let i = 0; i < model.trees.length; i++) {
            const leafVal = evalDecisionTree(model.trees[i], scaled);
            sumProb += leafVal[1]; // Index 1 represents positive disease class
        }
        return sumProb / model.trees.length;
    }

    function predictXGBoost(scaled, model) {
        if (model.type === "xgboost") {
            let sumScore = 0;
            for (let i = 0; i < model.trees.length; i++) {
                sumScore += evalDecisionTree(model.trees[i], scaled);
            }
            return 1 / (1 + Math.exp(-sumScore));
        } else if (model.type === "gradient_boosting") {
            const initMargin = model.init_margin;
            const lr = model.learning_rate;
            let sumScore = initMargin;
            for (let i = 0; i < model.trees.length; i++) {
                sumScore += lr * evalDecisionTree(model.trees[i], scaled);
            }
            return 1 / (1 + Math.exp(-sumScore));
        }
        return 0.5;
    }

    // ----------------------------------------------------
    // UI UPDATES
    // ----------------------------------------------------

    function updateUIResults(probs) {
        // Compute average risk
        const keys = Object.keys(probs);
        const avgProb = keys.reduce((sum, k) => sum + probs[k], 0) / keys.length;
        const avgPercentage = (avgProb * 100).toFixed(0);

        // Update Consensus gauge dial
        const gaugeFill = document.getElementById("gauge-fill");
        const gaugeValueText = document.getElementById("gauge-value");

        // Simple gauge rotation calculation (semi-circle)
        // 0% risk is -90deg, 100% risk is 90deg
        const rotDeg = (avgProb * 180) - 90;
        gaugeFill.style.transform = `rotate(${rotDeg}deg)`;
        gaugeValueText.textContent = `${avgPercentage}%`;

        // Update Consensus statement
        let highRiskCount = 0;
        keys.forEach(k => {
            if (probs[k] >= 0.5) highRiskCount++;
        });

        consensusRisk.textContent = `${highRiskCount} of ${keys.length} Models`;
        
        let riskClass = "risk-low";
        let riskStatus = "Healthy / Low Risk";
        if (avgProb >= 0.7) {
            riskClass = "risk-high";
            riskStatus = "High Disease Probability";
        } else if (avgProb >= 0.35) {
            riskClass = "risk-medium";
            riskStatus = "Moderate Risk (Monitor Closely)";
        }

        consensusStatus.className = `consensus-status ${riskClass}`;
        consensusStatus.textContent = riskStatus;

        // Individual model metric cards updates
        const modelIds = {
            "Logistic Regression": "val-lr",
            "SVM (RBF)": "val-svm",
            "Random Forest": "val-rf",
            "XGBoost / GB": "val-xgb"
        };

        keys.forEach(k => {
            const cardVal = document.getElementById(modelIds[k] || "val-lr");
            const bar = document.getElementById(`${modelIds[k] || "val-lr"}-bar`);
            if (cardVal && bar) {
                const pct = (probs[k] * 100).toFixed(0);
                cardVal.textContent = `${pct}%`;
                bar.style.width = `${pct}%`;

                // Color coding for cards
                const card = cardVal.closest(".model-mini-card");
                card.classList.remove("low-card", "med-card", "high-card");
                if (probs[k] >= 0.7) {
                    card.classList.add("high-card");
                } else if (probs[k] >= 0.35) {
                    card.classList.add("med-card");
                } else {
                    card.classList.add("low-card");
                }
            }
        });
    }

    // ----------------------------------------------------
    // CHARTS RENDERING (CHART.JS)
    // ----------------------------------------------------

    function renderROCChart(models) {
        const ctx = document.getElementById("chart-roc").getContext("2d");
        
        if (chartROC) {
            chartROC.destroy();
        }

        const modelColors = {
            "logistic_regression": "rgba(56, 189, 248, 1)", // cyan
            "svm": "rgba(168, 85, 247, 1)",                // purple
            "random_forest": "rgba(34, 197, 94, 1)",          // green
            "xgboost": "rgba(249, 115, 22, 1)"             // orange
        };

        const modelNames = {
            "logistic_regression": "Logistic Regression",
            "svm": "SVM",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost / GB"
        };

        const datasets = Object.keys(models).map(modelKey => {
            const curve = models[modelKey].metrics.roc_curve;
            // Zip fpr and tpr into {x, y} coordinate points
            const data = curve.fpr.map((fprVal, idx) => {
                return { x: fprVal, y: curve.tpr[idx] };
            });

            return {
                label: `${modelNames[modelKey]} (AUC: ${models[modelKey].metrics.roc_auc.toFixed(2)})`,
                data: data,
                borderColor: modelColors[modelKey],
                borderWidth: 2,
                fill: false,
                tension: 0.1,
                pointRadius: 1,
                pointHoverRadius: 4
            };
        });

        // Add Random Baseline
        datasets.push({
            label: "Random Guess (AUC: 0.50)",
            data: [{x: 0, y: 0}, {x: 1, y: 1}],
            borderColor: "rgba(156, 163, 175, 0.5)",
            borderWidth: 1.5,
            borderDash: [5, 5],
            fill: false,
            pointRadius: 0
        });

        chartROC = new Chart(ctx, {
            type: "line",
            data: { datasets: datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: { color: "#e2e8f0", boxWidth: 12, font: { size: 10 } }
                    },
                    tooltip: {
                        mode: "index",
                        intersect: false
                    }
                },
                scales: {
                    x: {
                        type: "linear",
                        title: { display: true, text: "False Positive Rate", color: "#94a3b8" },
                        ticks: { color: "#94a3b8" },
                        grid: { color: "rgba(51, 65, 85, 0.3)" },
                        min: 0,
                        max: 1
                    },
                    y: {
                        type: "linear",
                        title: { display: true, text: "True Positive Rate", color: "#94a3b8" },
                        ticks: { color: "#94a3b8" },
                        grid: { color: "rgba(51, 65, 85, 0.3)" },
                        min: 0,
                        max: 1
                    }
                }
            }
        });
    }

    function renderMetricsChart(models) {
        const ctx = document.getElementById("chart-metrics").getContext("2d");

        if (chartMetrics) {
            chartMetrics.destroy();
        }

        const modelNames = {
            "logistic_regression": "Logistic Reg",
            "svm": "SVM (RBF)",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost / GB"
        };

        const labels = Object.keys(models).map(key => modelNames[key]);
        const accuracyData = Object.keys(models).map(key => models[key].metrics.accuracy * 100);
        const f1Data = Object.keys(models).map(key => models[key].metrics.f1 * 100);

        chartMetrics = new Chart(ctx, {
            type: "bar",
            data: {
                labels: labels,
                datasets: [
                    {
                        label: "Accuracy",
                        data: accuracyData,
                        backgroundColor: "rgba(56, 189, 248, 0.7)",
                        borderColor: "rgba(56, 189, 248, 1)",
                        borderWidth: 1
                    },
                    {
                        label: "F1-Score",
                        data: f1Data,
                        backgroundColor: "rgba(168, 85, 247, 0.7)",
                        borderColor: "rgba(168, 85, 247, 1)",
                        borderWidth: 1
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: { color: "#e2e8f0" }
                    }
                },
                scales: {
                    x: {
                        ticks: { color: "#94a3b8" },
                        grid: { display: false }
                    },
                    y: {
                        ticks: { color: "#94a3b8", callback: value => value + "%" },
                        grid: { color: "rgba(51, 65, 85, 0.3)" },
                        min: 50,
                        max: 100
                    }
                }
            }
        });
    }

    function renderComparisonChart(probs) {
        const ctx = document.getElementById("chart-comparison").getContext("2d");

        if (chartComparison) {
            chartComparison.destroy();
        }

        const labels = Object.keys(probs);
        const data = labels.map(k => (probs[k] * 100).toFixed(1));

        // Generate colors matching thresholds
        const backgroundColors = data.map(val => {
            if (val >= 70) return "rgba(239, 68, 68, 0.75)"; // red
            if (val >= 35) return "rgba(245, 158, 11, 0.75)"; // amber
            return "rgba(34, 197, 94, 0.75)"; // green
        });

        const borderColors = data.map(val => {
            if (val >= 70) return "rgba(239, 68, 68, 1)";
            if (val >= 35) return "rgba(245, 158, 11, 1)";
            return "rgba(34, 197, 94, 1)";
        });

        chartComparison = new Chart(ctx, {
            type: "bar",
            data: {
                labels: labels,
                datasets: [{
                    label: "Risk Score (%)",
                    data: data,
                    backgroundColor: backgroundColors,
                    borderColor: borderColors,
                    borderWidth: 1.5
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: { callbacks: { label: context => `Risk probability: ${context.raw}%` } }
                },
                scales: {
                    x: {
                        ticks: { color: "#94a3b8" },
                        grid: { display: false }
                    },
                    y: {
                        ticks: { color: "#94a3b8", callback: value => value + "%" },
                        grid: { color: "rgba(51, 65, 85, 0.3)" },
                        min: 0,
                        max: 100
                    }
                }
            }
        });
    }

    function renderExplanationChart(scaled, lrModel, featureNames) {
        const ctx = document.getElementById("chart-explanation").getContext("2d");

        if (chartExplanation) {
            chartExplanation.destroy();
        }

        const coef = lrModel.coef[0];
        
        // Compute individual feature contribution terms w_i * x'_i
        const contributions = featureNames.map((name, idx) => {
            return {
                name: name,
                val: scaled[idx] * coef[idx]
            };
        });

        // Sort by absolute contribution magnitude descending
        contributions.sort((a, b) => Math.abs(b.val) - Math.abs(a.val));

        // Take top 8 contributors to avoid clutter
        const topContributions = contributions.slice(0, 8);
        const labels = topContributions.map(c => c.name);
        const data = topContributions.map(c => c.val);

        const backgroundColors = data.map(val => val > 0 ? "rgba(239, 68, 68, 0.75)" : "rgba(34, 197, 94, 0.75)");
        const borderColors = data.map(val => val > 0 ? "rgba(239, 68, 68, 1)" : "rgba(34, 197, 94, 1)");

        chartExplanation = new Chart(ctx, {
            type: "bar", // Chart.js horizontal bar chart is set by setting indexAxis: 'y'
            data: {
                labels: labels,
                datasets: [{
                    label: "Contribution Score",
                    data: data,
                    backgroundColor: backgroundColors,
                    borderColor: borderColors,
                    borderWidth: 1,
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (context) => {
                                const val = context.raw;
                                return val > 0 ? `Increases risk: +${val.toFixed(2)}` : `Decreases risk: ${val.toFixed(2)}`;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        ticks: { color: "#94a3b8" },
                        grid: { color: "rgba(51, 65, 85, 0.3)" },
                        title: { display: true, text: "Risk Impact (← Decreases | Increases →)", color: "#94a3b8" }
                    },
                    y: {
                        ticks: { color: "#94a3b8" },
                        grid: { display: false }
                    }
                }
            }
        });
    }
});
