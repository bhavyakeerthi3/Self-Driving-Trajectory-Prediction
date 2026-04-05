# Trajectory Path Prediction for Self Driving Cars

**Authors (Omitted as requested)**  
*School of Computer Science and Engineering*  
*Vellore Institute of Technology- AP*  
*Amaravati, India*

---

## Abstract
Trajectory path forecasting is a critical component of autonomous driving systems, enabling self-driving vehicles to anticipate the future movements of surrounding agents and navigate safely and efficiently. This study explores deep learning based trajectory prediction using both **Long Short-Term Memory (LSTM)** and **Transformer** models. These models leverage sequential data to capture complex temporal dependencies in agent motion, facilitating accurate multi-step trajectory forecasting. While LSTM networks effectively learn short-term dependencies, the Transformer model’s self-attention mechanism enhances its ability to process long-range dependencies, improving overall prediction accuracy. Experimental results demonstrate that both models contribute to precise trajectory forecasting, with Transformers showing superior performance in dynamic and unpredictable environments. Accurate trajectory prediction plays a vital role in safe route planning, collision avoidance, and overall decision-making in autonomous driving applications.

**Index Terms**—Trajectory prediction, LSTM, Deep learning, Autonomous vehicles, Path forecasting, Transformers.

---

## I. INTRODUCTION
In recent years, deep learning has emerged as one of the most potent and transformative technologies within the field of artificial intelligence (AI). Deep learning models, which are predicated on artificial neural networks comprising numerous layers, have exhibited remarkable abilities in learning intricate patterns from substantial amounts of data. Unlike traditional machine learning methods that depend heavily on manually crafted features and domain expertise, deep learning techniques possess the capability to autonomously learn hierarchical representations of data, rendering them exceptionally effective for addressing complex tasks such as image recognition, natural language processing, and time-series forecasting.

One of the primary strengths of deep learning resides in its capacity to model non-linear relationships and capture intricate dependencies within data. This ability is particularly valuable in dynamic and uncertain environments, wherein traditional rule-based or statistical methods encounter challenges in providing precise predictions. Consequently, deep learning has evolved into an indispensable tool across various applications, including autonomous driving.

In the realm of self-driving vehicles, precise trajectory prediction of surrounding agents—such as other automobiles, pedestrians, and cyclists—is imperative for safe and efficient navigation. Anticipating the future movements of these dynamic agents enables autonomous vehicles to make well-informed decisions regarding path planning, collision avoidance, and speed regulation. However, forecasting future trajectories in a complex traffic environment presents a formidable challenge owing to the unpredictability of human behavior, fluctuating road conditions, and interactions among multiple agents.

Conventional methods for trajectory prediction, including physics-based models or manually crafted behavioral models, frequently fail to generalize adequately across diverse scenarios. These approaches may not satisfactorily encapsulate the intricate temporal dependencies and interaction dynamics that affect an agent’s prospective movements. To surmount these limitations, deep learning models—particularly recurrent neural networks (RNNs)—have garnered attention for their proficiency in processing sequential data and learning temporal dependencies.

The primary contributions of this paper revolve around the development of deep learning-based models for accurate trajectory prediction in autonomous driving scenarios. We introduce both **Long Short-Term Memory (LSTM)** and **Transformer-based architectures** to model the motion of dynamic agents in traffic environments.

---

## II. LITERATURE REVIEW
Trajectory prediction is a crucial component in autonomous driving, and recent research has explored diverse methodologies to enhance its accuracy and robustness.

Recent studies have proposed hierarchical models combining data-driven deep learning with physics-informed principles (Liao et al., 2024), and emphasized the importance of interactive, task-driven assessments (Tran et al., 2023). Cui et al. (2023) utilized the **Argoverse dataset** to introduce Path-based Prediction (PBP), while other groups have employed PCA for driving style classification followed by LSTM forecasting.

Transformers have also gained traction for their ability to handle agent-agent interactions via self-attention (Yang et al., 2024). Overall, these studies demonstrate significant advancements in trajectory prediction through deep learning architectures, scenario-adaptive systems, and intention-aware frameworks.

---

## III. DATASET DESCRIPTION
The **Argoverse v1 dataset**, developed by Argo AI, is a comprehensive resource for autonomous driving research, focusing on 3D tracking and motion forecasting.
*   **3D Tracking Subset**: Includes 113 scenes with over 290,000 labeled 3D object tracks.
*   **Motion Forecasting Subset**: Consists of ~324,557 curated vehicle trajectory scenarios, each lasting 5 seconds and sampled at 10 Hz.

A distinctive strength of Argoverse is its inclusion of **High-Definition (HD) maps** covering 290 km of lanes, providing essential geometric and semantic metadata such as centerlines and drivable areas.

---

## IV. MODEL ARCHITECTURE
We explored two deep learning architectures—LSTM and Transformers—for vehicle trajectory prediction using sequential positional data (10 past time steps of $(x, y, z)$ coordinates).

### A. LSTM-based Model
Designed with two stacked LSTM layers (128 and 64 units) followed by Dense layers. It captures temporal dependencies effectively but faces challenges with long-range relationships due to vanishing gradients.

### B. Transformer-based Model
Leverages self-attention mechanisms to capture dependencies across time steps in parallel. It includes an embedding layer (128 dimensions), a 3-layer encoder with 4 attention heads, and a fully connected output layer. Transformers excel in capturing dependencies over longer horizons without sequential memory constraints.

---

## V. IMPLEMENTATION
The system utilizes:
*   **Language**: Python
*   **Frameworks**: TensorFlow, Keras, PyTorch
*   **Tools**: NumPy, Pandas, Matplotlib, Google Colab
*   **Hardware**: Intel i5/i7 (12GB RAM)

---

## VI. RESULTS

### A. Transformer Model
Demonstrates superior performance in capturing long-term dependencies.
*   **ADE**: 0.52 meters
*   **FDE**: 1.07 meters

### B. LSTM Model
Strong in sequential patterns but slightly less effective for long prediction horizons.
*   **ADE**: 0.58 meters
*   **FDE**: 1.23 meters

---

## VII. CONCLUSION
Transformers demonstrate superior performance in learning complex motion patterns compared to traditional recurrent models like LSTMs. Their ability to process sequences in parallel and capture long-range dependencies makes them a more robust and scalable solution for trajectory prediction in autonomous driving.
