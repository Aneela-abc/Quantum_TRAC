<<<<<<< HEAD
# Q-TRAC: 500-node Quantum Trust-Aware IoT Routing Prototype

## What is included
- 500-node synthetic IoT network (seed 23; 3,198 links in the supplied run).
- Four-qubit state-vector quantum feature encoding and measurement-derived trust proxy.
- Variational quantum trust classifier with a held-out 100-node test partition.
- Quantum-amplitude pheromone route-selection heuristic (QACO prototype).
- Compact QAOA-style candidate-route circuit.
- 16 generated quantum-focused figures (15 original circuit/quantum analyses plus one trust-classifier metrics figure).
- CSV predictions, route metrics, JSON experiment summary and research-paper notes/captions.

## Measured run (seed 23)
- Test accuracy: 0.800 (80/100 test nodes).
- Test precision: 0.738.
- Test recall: 0.918.
- Test F1: 0.818.
- QNN decision threshold: 0.365 (selected using training data only).
- 500 nodes, 3,198 edges, 8 candidate routes.

These are actual outputs of the included local simulation. They are not a guarantee of performance on real IoT devices or other datasets.

## Important scientific limitations
1. This uses a custom NumPy state-vector simulator; no IBM hardware, Qiskit Aer or PennyLane backend was executed.
2. Trust labels are synthetic and explicitly defined by a weighted rule over synthetic node attributes. Therefore the reported accuracy measures agreement with that generated rule, not real-world malicious-node detection accuracy.
3. The network is synthetic, not a physical deployment or public benchmark dataset.
4. The QAOA routine operates on a small list of candidate routes, not all possible paths in a 500-node graph.
5. No quantum speedup, security guarantee or novelty over all prior research is claimed.
6. Before publication, run repeated random seeds, confidence intervals, realistic attack scenarios, baseline comparisons and a literature/patent review.

## Run the project and interactive Streamlit dashboard (Windows PowerShell)
Open this project folder in VS Code, then open Terminal → New Terminal and run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python experiments/run_all_experiments.py
streamlit run app.py
```

Streamlit opens the dashboard in your browser, normally at `http://localhost:8501`. Keep the terminal running while using it. To stop the dashboard, press `Ctrl+C` in the terminal. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` once in that terminal, then activate again.

The dashboard includes an executive overview, node trust explorer, route comparison lab, classifier prediction view, downloadable CSVs and a 16-figure gallery. It reads the generated files under `results/` and `graphs/`. If you only want to reopen the dashboard later, activate the environment and run `streamlit run app.py`; rerun the experiment command only when you want to regenerate the results and figures.

## Main files
- `quantum_core/quantum_simulator.py`: quantum statevector, variational trust circuit, QAOA and amplitude-ACO routines.
- `network/iot_network.py`: 500-node network generation and route candidate generation.
- `experiments/run_all_experiments.py`: complete seeded experiment pipeline.
- `app.py`: interactive Streamlit dashboard for results, routing, trust analytics and figure gallery.
- `results/summary_results.json`: measured run summary.
- `results/quantum_trust_classifier_test.csv`: held-out predictions and labels.
- `results/route_quantum_metrics.csv`: candidate route measurements and quantum selection probabilities.
- `graphs/`: publication-resolution PNG figures.
- `research_paper/`: draft abstract, methodology, algorithm outlines and figure captions.


### Enhanced research figures
All 16 figures are regenerated at 320 DPI with a consistent publication-style visual theme, clearer annotations, improved typography, highlighted key values, and more informative heatmaps. Run `python generate_all_15_figures.py` to regenerate them.
=======
# Quantum_TRAC
>>>>>>> origin/main
