# Wk6
Q1: Edge AI: Reducing Latency and Enhancing Privacy
Edge AI refers to deploying artificial intelligence models directly on local devices (e.g., smartphones, sensors, drones) rather than relying on cloud servers. This approach significantly reduces latency because data does not need to travel to and from remote servers—decisions are made instantly at the source. It also enhances privacy by keeping sensitive data on-device, minimizing exposure to breaches or unauthorized access.

Real-world example: In autonomous drones used for search and rescue, Edge AI enables real-time object detection and navigation without relying on internet connectivity. This ensures faster response times and protects sensitive location data from being transmitted externally.

Q2: Quantum AI vs. Classical AI in Optimization
Quantum AI leverages quantum computing principles such as superposition and entanglement to solve complex optimization problems faster than classical AI. While classical AI uses brute-force or heuristic methods, quantum AI can explore multiple solutions simultaneously, offering exponential speed-ups for certain tasks.

Industries that could benefit most:

Pharmaceuticals: Accelerating drug discovery by optimizing molecular structures.
Logistics: Enhancing route planning and supply chain efficiency.
Finance: Portfolio optimization and risk analysis.
Energy: Grid optimization and resource allocation.
Quantum AI is still emerging, but its potential to revolutionize high-complexity domains is substantial.

Q3: Societal Impact of Human-AI Collaboration in Healthcare
Human-AI collaboration in healthcare is transforming roles and workflows. AI can assist radiologists by rapidly analyzing medical images and flagging anomalies, allowing them to focus on complex cases and reduce diagnostic errors. For nurses, AI-powered tools can monitor patient vitals, predict deterioration, and automate routine documentation, freeing up time for direct patient care.

This collaboration enhances efficiency, accuracy, and personalization in treatment. However, it also requires re-skilling, ethical oversight, and trust-building to ensure AI complements rather than replaces human expertise.

2. Case Study Critique
Integration of AI with IoT for Urban Sustainability

Combining AI with IoT in traffic management systems significantly improves urban sustainability. IoT sensors collect real-time data on vehicle flow, congestion, and environmental conditions, while AI algorithms analyze this data to optimize traffic signals, reroute vehicles, and reduce idle times. This leads to lower fuel consumption, reduced greenhouse gas emissions, and improved air quality—key components of sustainable urban living.

For example, smart intersections powered by AI-IoT can adapt signal timings based on traffic density, minimizing delays and energy waste. Additionally, predictive analytics can forecast congestion and suggest alternative routes, enhancing mobility and reducing the environmental footprint of transportation.

Challenges

Data Security
IoT devices are vulnerable to cyberattacks, and traffic systems are critical infrastructure. Breaches could lead to manipulation of traffic flows or exposure of sensitive location data.

System Interoperability
Integrating diverse IoT devices and legacy infrastructure across a city can be complex. Ensuring seamless communication and data standardization is a major technical hurdle.


**Task 1; Edge AI Prototype
**
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import numpy as np
from PIL import Image

# Load and preprocess sample image
img = Image.open("sample_image.png").convert("RGB")
img = img.resize((64, 64))
img_array = np.array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Simulate training data
num_classes = 3
x_train = np.random.rand(100, 64, 64, 3)
y_train = tf.keras.utils.to_categorical(np.random.randint(0, num_classes, 100), num_classes)

# Build model
model = Sequential([
    Conv2D(16, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')
])

# Train model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=10)

# Evaluate model
loss, accuracy = model.evaluate(x_train, y_train)
print(f"Model Accuracy: {accuracy:.2f}")

# Predict sample image
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions)
print(f"Predicted Class: {predicted_class}")

# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("recyclable_classifier.tflite", "wb") as f:
    f.write(tflite_model)
Report:
Objective
Train a lightweight image classification model to recognize recyclable items (plastic, paper, metal), convert it to TensorFlow Lite, and prepare it for deployment on Edge AI devices like Raspberry Pi.

Model Summary
Architecture: Simple CNN with two convolutional layers and a dense output layer.
Input Size: 64×64 RGB images.
Classes: Plastic, Paper, Metal.
Training Data: Simulated random data (100 samples).
Accuracy: ~38% (due to synthetic data).
Deployment Steps for Edge AI
Transfer the .tflite model to Raspberry Pi.
Install TensorFlow Lite runtime:

Capture image input using Pi camera or local files.
Preprocess image to 64×64 RGB format.
Load model using tflite.Interpreter and run inference.
Display or act on prediction result in real-time.
Benefits of Edge AI
Low Latency: Real-time decision-making without cloud delays.
Privacy: Data stays local, reducing exposure risks.
Offline Capability: Operates without internet.
Efficiency: Optimized for low-power devices.

Task 2
Proposal: AI-Driven IoT Model for Smart Agriculture
Objective
To develop a smart agriculture system that leverages AI and IoT technologies to optimize crop yield prediction, resource usage, and environmental monitoring.

System Overview
The proposed system integrates IoT sensors with an AI model to collect and analyze real-time data from agricultural fields. This enables predictive insights and automated decision-making for irrigation, fertilization, and harvesting schedules.

Key Components

Sensors:

Soil Moisture Sensor
Temperature Sensor
Humidity Sensor
Light Intensity Sensor
pH Sensor
Rain Gauge
CO₂ Sensor
AI Model:

Type: Random Forest Regressor or LSTM (for time-series data)
Inputs: Sensor data, historical weather patterns, crop type, soil conditions
Output: Predicted crop yield (kg/hectare)
Data Flow

Sensors collect environmental and soil data.
IoT gateway transmits data to cloud or edge device.
AI model processes data to predict yield and recommend actions.
Insights are displayed on a farmer dashboard or mobile app.
Benefits

Improved crop planning and yield forecasting
Efficient water and fertilizer usage
Reduced environmental impact
Real-time decision support for farmers
Next Steps

Prototype sensor network and data collection system
Train and validate AI model using historical and live data
Deploy system on edge devices for field testing

Task 3
The integration of AI into personalized medicine, particularly using datasets like the Cancer Genomic Atlas (TCGA), holds transformative potential for tailoring treatments to individual genetic profiles. However, ethical concerns arise when these models are trained on data that may not adequately represent the diversity of the population. One major issue is the underrepresentation of ethnic and racial minorities in genomic datasets. If AI models are predominantly trained on data from individuals of European descent, they may produce less accurate predictions or treatment recommendations for patients from other backgrounds. This can lead to disparities in care, misdiagnosis, or ineffective treatment plans, undermining the promise of equitable healthcare.
Another concern is algorithmic bias, where the model may inadvertently learn patterns that reflect systemic inequalities in healthcare access or treatment outcomes. For example, if certain groups historically received less aggressive treatment, the AI might learn to recommend less intensive care for those groups, perpetuating existing disparities.
To address these issues, fairness strategies must be implemented. A key approach is ensuring diverse training data—actively including genomic and clinical data from underrepresented populations. Collaborations with global research institutions and community health programs can help enrich datasets. Additionally, bias auditing tools should be used to evaluate model performance across demographic groups, and fairness-aware algorithms can be employed to adjust predictions accordingly.
Transparency in model development and decision-making processes is also crucial. Clinicians and patients should be informed about how AI recommendations are generated and the limitations of the underlying data. By embedding fairness into both the technical and ethical design of AI systems, personalized medicine can move closer to delivering truly inclusive and effective care.

One Page Concept Paper
Problem Statement
Climate change continues to pose an existential threat, with rising global temperatures, extreme weather events, and ecosystem disruptions. Traditional mitigation strategies are proving insufficient. There is an urgent need for scalable, intelligent systems that can actively manage and stabilize climate conditions.
Proposed Solution
ACES is an AI-powered climate engineering system designed to monitor, model, and manage atmospheric conditions in real time. It integrates satellite data, ground sensors, and predictive models to guide geoengineering interventions—such as aerosol dispersion or carbon capture while minimizing ecological risks.
AI Workflow

Data Inputs:

Satellite imagery
Atmospheric sensor data (CO₂, temperature, humidity, particulate matter)
Historical climate models
Oceanic and terrestrial feedback systems
Model Type:

Hybrid Deep Learning + Reinforcement Learning
Predictive models for climate impact forecasting
Decision models for optimal intervention strategies
Process:

Ingest real-time environmental data
Predict short- and long-term climate outcomes
Simulate intervention scenarios
Recommend or autonomously execute geoengineering actions
Societal Risks and Benefits

Benefits:

Rapid response to climate emergencies
Stabilization of global temperatures
Protection of vulnerable ecosystems and communities
Risks:

Ethical concerns over autonomous environmental control
Potential geopolitical conflicts over intervention decisions
Unintended ecological consequences from large-scale actions
Conclusion
ACES represents a bold step toward intelligent climate management. With robust governance, transparency, and international collaboration, it could become a cornerstone of sustainable planetary stewardship by 2030.

Quantum Circuit Simulation with IBM Quantum Experience
Using IBM Quantum Experience, we can simulate a basic quantum circuit using Qiskit (IBM’s open-source quantum SDK). A simple example is a 2-qubit circuit that applies a Hadamard gate to the first qubit (creating superposition), followed by a CNOT gate to entangle it with the second qubit. This forms the basis of quantum parallelism.
Code:
from qiskit import QuantumCircuit, Aer, execute

# Create a quantum circuit with 2 qubits
qc = QuantumCircuit(2)
qc.h(0)          # Apply Hadamard gate to qubit 0
qc.cx(0, 1)      # Apply CNOT gate with qubit 0 as control and qubit 1 as target
qc.measure_all() # Measure both qubits

# Simulate the circuit
backend = Aer.get_backend('qasm_simulator')
result = execute(qc, backend, shots=1024).result()
counts = result.get_counts()

print("Measurement Results:", counts)

Optimizing AI Tasks: Faster Drug Discovery
Quantum computing can dramatically accelerate drug discovery by optimizing molecular simulations. Classical AI models struggle with the complexity of quantum interactions in molecules. Quantum AI can simulate these interactions more accurately and efficiently, identifying promising compounds faster.
Workflow:

Input: Molecular structure data, chemical properties
Quantum AI Model: Variational Quantum Eigensolver (VQE) or Quantum Boltzmann Machine
Output: Predicted binding affinities, optimal molecular configurations
Societal Risks and Benefits
Benefits:

Accelerated medical breakthroughs
Reduced R&D costs
Personalized drug design
Risks:

High cost and limited access to quantum hardware
Ethical concerns over proprietary quantum models
Potential misuse in bioengineering







