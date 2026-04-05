# Self-Driving-Trajectory-Prediction

![Trajectory Prediction Overview](https://img.shields.io/badge/Status-Project-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%20%7C%20PyTorch-orange.svg)

## Project Overview
This repository contains the research and implementation of trajectory path forecasting for autonomous vehicles. Forecasting the movement of surrounding agents is critical for safe navigation and collision avoidance in self-driving systems. This study explores and compares two key deep learning architectures: **Long Short-Term Memory (LSTM)** and **Transformers**.

### Key Features
- **Deep Learning Architectures**: Implementation of both recurrent (LSTM) and attention-based (Transformer) models.
- **Dataset**: Built using the **Argoverse v1** motion forecasting dataset, utilizing bird's-eye-view (2D centroid) trajectory data.
- **Model Comparison**: Insights into the effectiveness of sequential processing vs. self-attention mechanisms in dynamic driving environments.

## Directory Structure
- `deep_learning_final.ipynb`: Main Jupyter Notebook with model training, evaluation, and visualization.
- `RESEARCH_PAPER.md`: Detailed academic study on trajectory path prediction using LSTM & Transformers.

## Model Summary
| Metric | LSTM Model | Transformer Model |
| :--- | :--- | :--- |
| **ADE (Average Displacement Error)** | 0.58 m | **0.52 m** |
| **FDE (Final Displacement Error)** | 1.23 m | **1.07 m** |

*Conclusion: Transformers demonstrate superior performance in learning long-range dependencies and multi-agent interactions.*

## Installation & Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/bhavyakeerthi3/Self-Driving-Trajectory-Prediction.git
   ```
2. Install dependencies (recommended to use a virtual environment):
   ```bash
   pip install tensorflow torch numpy pandas matplotlib scikit-learn
   ```
3. Open the notebook:
   ```bash
   jupyter notebook deep_learning_final.ipynb
   ```

## License
This project is for research and educational purposes.
