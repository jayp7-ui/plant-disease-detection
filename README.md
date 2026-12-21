Automated Plant Disease Detection and Classification

About the Project

Automated Plant Disease Detection and Classification is a machine learning-based project developed to identify plant diseases from leaf images.

The system uses transfer learning with a pretrained ResNet50 model to classify plant leaf images into 38 categories. A Streamlit web application allows users to upload a leaf image, view the predicted disease and confidence score, and access related remedy and prevention information.

The project uses the PlantVillage dataset for model training and evaluation.

Objectives

- Develop an image-based plant disease classification system.
- Apply transfer learning using ResNet50.
- Classify plant leaf images into 38 categories.
- Evaluate the trained model using classification metrics.
- Provide a web interface for image-based predictions.
- Display remedy and prevention information for identified diseases.

Features

- Upload plant leaf images in JPG, JPEG and PNG formats.
- Automatic image resizing and preprocessing.
- Classification across 38 plant disease and healthy-leaf categories.
- Display predicted disease and confidence score.
- Show related plant, remedy and prevention information.
- Visualize model training and evaluation results.

Technologies Used

Technology| Purpose
Python| Programming language
TensorFlow / Keras| Deep learning
ResNet50| Image feature extraction
NumPy| Numerical operations
Pandas| Remedy data processing
Pillow| Image processing
Scikit-learn| Model evaluation
Matplotlib| Result visualization
Streamlit| Web application
Google Colab| Model training

Dataset

The project uses the PlantVillage dataset.

- Total images: 54,309
- Number of classes: 38
- Data type: Plant leaf images
- Task: Multi-class image classification

Model Architecture

The classification model uses a pretrained ResNet50 network as a feature extractor, followed by additional classification layers.

Architecture:

Input Image (224 × 224)
        |
Pretrained ResNet50
        |
Global Average Pooling
        |
Dense Layer (512, ReLU)
        |
Dropout (0.5)
        |
Dense Layer (38, Softmax)
        |
Predicted Class

Model Evaluation

The model's reported evaluation results are:

Metric| Score
Accuracy| 98.6619%
Precision| 98.7077%
Recall| 98.6619%
F1-score| 98.6612%

These are reported test-set evaluation results. Performance on real-world plant images may differ from the results obtained on the dataset.

Results and Visualizations

The project includes the following training and evaluation visualizations.

Training Accuracy

"Accuracy Curve" (results/accuracy_curve.png)

Training Loss

"Loss Curve" (results/loss_curve.png)

Confusion Matrix

"Confusion Matrix" (results/confusion_matrix.png)

Classification Report Heatmap

"Classification Report Heatmap" (results/classification_report_heatmap.png)

Per-Class F1-Score

"Per-Class F1 Score" (results/per_class_f1_score.png)

Precision vs Recall

"Precision vs Recall" (results/precision_vs_recall.png)

Project Structure

plant_disease_detection/
│
├── check_model/
│   └── Check_model.py
│
├── evaluation/
│   ├── class_names.json
│   ├── classification_report.csv
│   ├── confusion_matrix.npy
│   ├── predictions.npy
│   ├── y_pred.npy
│   └── y_true.npy
│
├── notebooks/
│   └── Plant_Disease_Final.ipynb
│
├── results/
│   ├── accuracy_curve.png
│   ├── classification_report_heatmap.png
│   ├── confusion_matrix.png
│   ├── loss_curve.png
│   ├── per_class_f1_score.png
│   └── precision_vs_recall.png
│
├── scripts/
│   ├── classification_heatmap.py
│   ├── per_class_f1.py
│   └── precision_recall.py
│
├── app.py
├── evaluation_graphs.py
├── graph.ipynb
├── remedies.csv
├── requirements.txt
├── .gitignore
└── README.md

Installation and Setup

1. Clone the repository

git clone https://github.com/jayp7-ui/plant-disease-detection.git

2. Open the project directory

cd plant-disease-detection

3. Create a virtual environment

python -m venv venv

4. Activate the environment (Windows)

venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

Trained Model

The Streamlit application expects the trained model file:

"best_model_stage2.keras"

Place this file in the project root directory, alongside "app.py".

The trained model is not included in the repository because of its file size. It should be obtained separately.

Running the Application

Run the following command from the project directory:

streamlit run app.py

The application will open in your default web browser.

Limitations

- The model is trained using the PlantVillage dataset.
- Performance on real-world images may differ due to lighting, backgrounds, image quality and environmental conditions.
- Predictions should be treated as assistance rather than a replacement for professional agricultural diagnosis.
- Remedy information depends on the available entries in "remedies.csv".

Future Improvements

- Improve classification performance on real-world field images.
- Include more diverse plant leaf images.
- Improve the prediction interface.
- Optimize model size and inference performance.
- Expand and validate the remedy information database.

Repository

GitHub: https://github.com/jayp7-ui/plant-disease-detection
