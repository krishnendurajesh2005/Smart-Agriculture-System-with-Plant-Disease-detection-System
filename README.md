# 🌱 Integrated Smart Agriculture System for Crop Yield Prediction and Plant Disease Detection Using Machine Learning and Deep Learning

## 📌 Project Overview

Agriculture plays an important role in food security and economic development. However, farmers face several challenges, including plant diseases, unpredictable crop yields, and difficulties in making informed agricultural decisions.

The **Integrated Smart Agriculture System** is designed to support agricultural decision-making using Machine Learning (ML) and Deep Learning (DL).

The project combines two major functionalities:

1. **Plant Disease Detection:** Uses a Convolutional Neural Network (CNN) to identify plant diseases from leaf images and classify them into 23 different categories.
2. **Crop Yield Prediction:** Uses a Random Forest Regression model to predict crop yield based on the country, crop type, and year.

The system integrates both functionalities into a single application concept, providing an accessible way to analyze plant health and estimate crop productivity.

---

## 🎯 Project Objectives

- Develop an image-based plant disease detection system using Deep Learning.
- Classify plant leaves into healthy and diseased categories.
- Build a crop yield prediction model using Machine Learning.
- Analyze agricultural data to identify patterns in crop production.
- Evaluate model performance using appropriate evaluation metrics.
- Integrate both prediction systems into a unified application.

---

## ⚙️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Image Processing | PIL, NumPy |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Dataset Management | Hugging Face Datasets |
| Application Interface | Gradio |
| Development Environment | Google Colab |
| Version Control | Git, GitHub |

---

# 🌿 Module 1: Plant Disease Detection Using CNN

## 1.1 Dataset Description

The plant disease detection model uses the **Plant Disease Detection dataset** available on Hugging Face.

**Dataset:** [Gunjan12r/plant-disease-detection](https://huggingface.co/datasets/Gunjan12r/plant-disease-detection)

Dataset distribution:

| Dataset Split | Number of Images |
|---|---:|
| Training | 28,580 |
| Validation | 3,572 |
| Testing | 3,573 |
| **Total** | **35,725** |

The dataset contains 23 classes covering different plant species and their corresponding healthy or diseased conditions.

### Plant Categories

- Apple
- Corn (Maize)
- Pepper (Bell)
- Potato
- Tomato

### Disease Classes

The model identifies the following 23 categories:

- Apple Scab
- Apple Black Rot
- Apple Cedar Apple Rust
- Apple Healthy
- Corn Cercospora Leaf Spot / Gray Leaf Spot
- Corn Common Rust
- Corn Northern Leaf Blight
- Corn Healthy
- Pepper Bacterial Spot
- Pepper Healthy
- Potato Early Blight
- Potato Late Blight
- Potato Healthy
- Tomato Bacterial Spot
- Tomato Early Blight
- Tomato Late Blight
- Tomato Leaf Mold
- Tomato Septoria Leaf Spot
- Tomato Spider Mites
- Tomato Target Spot
- Tomato Yellow Leaf Curl Virus
- Tomato Mosaic Virus
- Tomato Healthy

## 1.2 Data Preprocessing

Before training the CNN model, the images undergo preprocessing to ensure consistency.

The following steps are performed:

1. **Image Loading:** Images are loaded from the Hugging Face dataset.
2. **RGB Conversion:** Images are converted into RGB format to maintain three color channels.
3. **Image Resizing:** Each image is resized to 128 × 128 pixels.
4. **Normalization:** Pixel values are scaled from the range 0–255 to 0–1.
5. **Label Encoding:** Each disease category is represented using an integer label.
6. **Dataset Preparation:** The images are organized into training, validation, and testing datasets.

## 1.3 CNN Model Architecture

A Convolutional Neural Network (CNN) is used for plant disease classification.

CNNs are particularly useful for image classification because they automatically learn visual features such as edges, textures, shapes, and patterns.

The implemented architecture consists of:

| Layer | Configuration | Purpose |
|---|---|---|
| Input Layer | 128 × 128 × 3 | Accepts RGB images |
| Convolutional Layer 1 | 32 filters, 3 × 3, ReLU | Extracts basic image features |
| Max Pooling Layer 1 | 2 × 2 | Reduces spatial dimensions |
| Convolutional Layer 2 | 64 filters, 3 × 3, ReLU | Extracts intermediate features |
| Max Pooling Layer 2 | 2 × 2 | Reduces feature map dimensions |
| Convolutional Layer 3 | 128 filters, 3 × 3, ReLU | Extracts complex features |
| Max Pooling Layer 3 | 2 × 2 | Reduces spatial dimensions |
| Flatten Layer | — | Converts feature maps into a vector |
| Dense Layer | 128 neurons, ReLU | Learns classification patterns |
| Dropout Layer | 0.5 | Helps reduce overfitting |
| Output Layer | 23 neurons, Softmax | Predicts the disease category |

**Training Configuration:**

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Evaluation Metric: Accuracy
- Number of Epochs: 5
- Batch Size: 32
- Image Size: 128 × 128

## 1.4 Plant Disease Detection Results

The trained CNN model was evaluated using the separate test dataset.

| Evaluation Metric | Result |
|---|---:|
| Training Accuracy | 77.91% |
| Validation Accuracy | 86.59% |
| Test Accuracy | **85.67%** |
| Test Loss | 0.4424 |

The classification report and confusion matrix were also generated to examine the model's performance across individual disease categories.

### Evaluation Visualizations

The following visualizations are available in the `results/` directory:

- Confusion Matrix
- Classification Report
- Training and Validation Performance Graphs
- Additional model evaluation visualizations

These visualizations help identify correctly classified samples and categories where the model has difficulty distinguishing between diseases.

---

# 🌾 Module 2: Crop Yield Prediction Using Random Forest Regression

## 2.1 Dataset Description

The crop yield prediction module uses an agricultural dataset containing historical crop yield information across different countries and years.

**Dataset Source:** [Crop Yield Prediction Dataset](https://github.com/hasana157/Crop-Yield-Prediction-System)

The dataset contains:

- Total Records: 56,717
- Total Columns: 12
- Missing Values: None

### Dataset Attributes

The original dataset includes:

- Domain Code
- Domain
- Area Code
- Area
- Element Code
- Element
- Item Code
- Item
- Year Code
- Year
- Unit
- Value

For model development, the following attributes were selected:

| Feature | Description |
|---|---|
| Area | Country or geographical region |
| Item | Crop type |
| Year | Agricultural year |
| Value | Crop yield (target variable) |

The dataset includes multiple crop types, such as:

- Maize
- Potatoes
- Rice (Paddy)
- Wheat
- Cassava
- Sorghum
- Soybeans
- Sweet Potatoes
- Yams
- Plantains

## 2.2 Data Preprocessing

The following preprocessing operations were performed:

1. Selected the relevant columns: Area, Item, Year, and Value.
2. Used Label Encoding to convert country and crop names into numerical representations.
3. Separated the input features and target variable.
4. Split the dataset into training and testing sets using an 80:20 ratio.

The dataset was divided using `train_test_split` with `random_state=42`.

## 2.3 Random Forest Regression Model

Random Forest Regression is an ensemble learning algorithm that combines multiple decision trees to produce a prediction.

Each tree generates an individual prediction, and the final output is obtained by averaging the predictions of the trees.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Regressor |
| Number of Estimators | 100 |
| Random State | 42 |
| Parallel Processing | Enabled |
| Training Split | 80% |
| Testing Split | 20% |

The model uses country, crop type, and year as input features to estimate crop yield.

## 2.4 Crop Yield Prediction Results

The model was evaluated using the following regression metrics:

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 5,740.27 |
| Mean Squared Error (MSE) | 168,887,130.01 |
| Root Mean Squared Error (RMSE) | 12,995.66 |
| R² Score | **0.9634** |

The model achieved an R² score of 0.9634 on the test split, indicating that it explained approximately 96.34% of the variance in the test-set target values.

**Note:** R² is a regression evaluation metric and should not be interpreted as classification accuracy.

---

# 🖥️ System Integration

The project is designed to bring both machine learning functionalities together through a unified Gradio-based interface.

The application concept includes two main sections:

### 1. Plant Disease Detection

- User uploads a plant leaf image.
- The image is resized and normalized.
- The CNN model processes the image.
- The system displays the predicted disease category and confidence score.

### 2. Crop Yield Prediction

- User selects a country or geographical region.
- User selects a crop type.
- User enters the year.
- The Random Forest model processes the input.
- The system displays the estimated crop yield in hg/ha.

---

# 📂 Project Structure

The repository is organized as follows:

```text
Smart-Agriculture-System/
│
├── models/
│   ├── class_names.json
│   ├── area_encoder.pkl
│   └── item_encoder.pkl
│
├── results/
│   ├── confusion_matrix.png
│   ├── classification_report.png
│   └── other evaluation images
│
├── Smart_Agriculture_System.ipynb
├── README.md
└── project code.pdf
```

The large trained model files are hosted separately on Google Drive because of their file sizes.

---

# 📥 Trained Model Downloads

The trained model files can be accessed through the following Google Drive links:

| Model | Download |
|---|---|
| Plant Disease Detection Model | [Download `.keras` Model](https://drive.google.com/file/d/1lHPCSxenC1U5MDFnN0uTmpRdSIJmCewo/view?usp=sharing) |
| Crop Yield Prediction Model | [Download `.pkl` Model](https://drive.google.com/file/d/1YR90y5DN_HebkUUdqenBtv8E8RMysLEK/view?usp=sharing) |

**Additional model files available in the repository:**

- `class_names.json`
- `area_encoder.pkl`
- `item_encoder.pkl`

Make sure the Google Drive files are shared with **Anyone with the link – Viewer** access.

---

# 🚀 How to Run the Project

## Option 1: Google Colab

1. Clone or download this GitHub repository.
2. Download the trained model files using the Google Drive links above.
3. Upload the project notebook `Smart_Agriculture_System.ipynb` to Google Colab.
4. Upload or mount the required datasets and model files.
5. Install the required Python libraries.
6. Execute the notebook cells in sequence.
7. Use the prediction functions to test plant disease detection and crop yield prediction.

## Option 2: Local Environment

Clone the repository:

```bash
git clone [YOUR_GITHUB_REPOSITORY_URL](https://github.com/krishnendurajesh2005/Smart-Agriculture-System-with-Plant-Disease-detection-System.git)
```

Navigate into the project directory:

```bash
cd Smart-Agriculture-System
```

Install the required libraries:

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn pillow datasets gradio
```

Download the trained models and place them in the appropriate model directory before running the notebook or application code.

---

# 📊 Model Evaluation

The project uses different evaluation metrics for the two prediction tasks.

### Plant Disease Detection

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Crop Yield Prediction

- Mean Absolute Error
- Mean Squared Error
- Root Mean Squared Error
- R² Score

Using these metrics provides a better understanding of model performance than relying on a single evaluation value.

---

# ⚠️ Limitations

- The plant disease model is trained on a specific dataset of 23 classes. It may not correctly identify diseases outside those categories.
- Prediction confidence does not guarantee that a plant has a particular disease.
- Crop yield prediction uses historical country, crop, and year information.
- Weather conditions, soil characteristics, irrigation, fertilizer usage, and other agricultural factors are not included in the current crop yield model.
- The crop yield model uses a random train-test split, so its reported performance does not establish how well it predicts completely unseen future years or regions.
- Predictions for years outside the training data should be treated as estimates rather than reliable forecasts.

---

# 🔮 Future Enhancements

The project can be improved through the following additions:

- Increase the number of plant disease categories.
- Improve CNN performance through data augmentation and hyperparameter tuning.
- Explore transfer learning models such as MobileNetV2 and ResNet.
- Include weather, soil, rainfall, and fertilizer data in crop yield prediction.
- Evaluate crop yield models using time-based validation.
- Add explainable AI techniques to understand model predictions.
- Deploy the integrated application as a publicly accessible web application.
- Develop a mobile-friendly interface for farmers.

---

# 👩‍💻 Project Information

**Project Title:** Integrated Smart Agriculture System for Crop Yield Prediction and Plant Disease Detection Using Machine Learning and Deep Learning

**Domain:** Machine Learning and Deep Learning

**Programming Language:** Python

**Development Environment:** Google Colab

**Project Type:** Academic Project

---

## 📌 Conclusion

The Integrated Smart Agriculture System demonstrates how Machine Learning and Deep Learning can be applied to agricultural problems.

By combining CNN-based plant disease classification with Random Forest-based crop yield prediction, the project provides two complementary tools that can support agricultural analysis and decision-making.

The system serves as a foundation for developing more comprehensive smart agriculture solutions by incorporating additional environmental and agricultural parameters in future versions.
