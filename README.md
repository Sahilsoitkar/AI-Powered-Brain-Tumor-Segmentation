 Hello ,
 This my final year project. 
 Before diving into project i want to tell you that,
 Honestly, I have put a lot of time and effort to make this working. I always wanted to contribute in health sector. May be this work, but my intention was to make it sutable for doctors.

I will keep on updating it as much as possible, with my learnings and new emerging technologys in it for sure.

Here we go ...

Name of Project:- AI Powered Brain Tumor Segmentation

 Self-Supervised Learning for Brain Tumor Segmentation, Explainable AI & Uncertainty Analysis

Problem Statement:- 
Brain tumor identification and segmentation from MRI scans is a challenging task because it requires careful examination of medical images and accurate identification of tumor-affected regions. Manual analysis can be time-consuming and may involve variations in interpretation.

The project aims to develop an AI-powered brain tumor segmentation system using Self-Supervised Learning (SSL) and U-Net to automatically identify and segment tumor regions from MRI images. It also integrates Grad-CAM-based explainability and prediction uncertainty analysis to provide additional insights into model predictions through an interactive Streamlit dashboard.

In simple words
The main problem we are trying to solve is:

How can we use AI to automatically identify and highlight suspected brain tumor regions in MRI scans while also providing visual explanations and information about prediction uncertainty?
Main objectives
1. Automate brain tumor region segmentation from MRI images.
2. Improve segmentation performance using Self-Supervised Learning.
3. Compare SSL-pretrained U-Net with a normal U-Net.
4. Visualize model attention using Grad-CAM.
5. Display prediction uncertainty.
6. Provide an interactive dashboard for MRI analysis.

Important: This project focuses on tumor segmentation, not definitive cancer diagnosis or determining whether a patient has a tumor.

An AI-powered medical image analysis platform that uses "Self-Supervised Learning (SSL) and U-Net" to segment brain tumor regions from MRI scans. The system combines deep learning, Explainable AI (Grad-CAM), and prediction uncertainty analysis through an interactive Streamlit dashboard.


# 1.  Project Overview

Brain tumor analysis through MRI scans requires identifying and segmenting abnormal regions accurately. Manual analysis can be time-consuming and requires specialized expertise.

This project aims to develop an AI-based system that analyzes MRI images, predicts tumor regions, and provides visual insights into the model's predictions.

The project explores how Self-Supervised Learning can improve U-Net segmentation performance by learning useful image representations before the segmentation task.

The Brain Tumor Intelligence Platform has been successfully deployed on Streamlit Community Cloud, providing an interactive web-based experience for exploring brain tumor segmentation, Grad-CAM explainability, and uncertainty analysis.

### Source Code Ownership & Project Availability

The complete project source code, trained models, development files, and implementation are maintained by the project owner in a local development environment and a separate private GitHub repository.

This public repository is created to showcase the project's architecture, workflow, screenshots, evaluation results, and technical documentation.

The project has been successfully deployed on Streamlit Community Cloud. The live deployment demonstrates the working application and its implemented features.

**Live Application:** The link is already attached go and check it out. 

The complete implementation is available with the project owner for demonstration and verification purposes, if required.


# 2. Key Features

- MRI Image Upload:- Upload brain MRI images in JPG, JPEG, or PNG format.
- Sample MRI Selection:- Choose from 10 sample MRI images for demonstration and testing.
- MAT to JPG Conversion:- Convert dataset `.mat` files into viewable MRI images.
- Self-Supervised Learning::- Learn useful image representations through self-supervised pretraining.
- U-Net Segmentation::- Predict and highlight tumor regions in MRI scans.
- Tumor Area Analysis:- Calculate predicted tumor area and tumor pixel count.
- Explainable AI (Grad-CAM):- Generate attention heatmaps to visualize regions influencing model predictions.
- Prediction Uncertainty:- Estimate pixel-wise uncertainty and derive prediction confidence metrics.
- Interactive Dashboard:- Explore MRI scans, segmentation masks, overlays, and analysis results through an interactive Streamlit dashboard.

# 3. Project Architecture

Project Architecture Diagram

![Project Architecture](Project_Architecture/project_architecture.png)

# Directory and File Description

Floder name:- 'assets/'

Contains the background image used to enhance the Streamlit dashboard interface.

Folder name:- `Dashboard Screenshots/` 
Description:- Contains screenshots demonstrating the application interface, MRI sample selection, and AI analysis results.

Folder name :- 'Demo_Images/'
Description:- Contains 10 sample brain MRI images used for demonstration and testing.

Folder name:- `Models/` 
Description :- Stores the trained baseline U-Net, SSL encoder weights, and SSL-pretrained U-Net models. 

Folder name :- 'Project Architecture/'
Description:- Contains the project architecture diagram.

Folder name:- `SRC/` 
Description:- Contains Python modules for dataset processing, model development, evaluation, explainability, and uncertainty analysis.

Folder name:-`app.py` 
Description:- Main Streamlit application entry point.

Folder name :- `requirements.txt` 
Description :-  Lists the required Python libraries and their versions. 

Folder name :- `.gitignore` 
Description:- Specifies files and folders excluded from Git tracking.

Folder name:- `README.md` 
Description:- Provides project documentation and setup instructions.

# 4. System Architecture and Workflow

The project follows an end-to-end deep learning-based image segmentation pipeline, from MRI image input and preprocessing to tumor segmentation, explainability, and uncertainty analysis.

The platform allows users to upload their own MRI images or select from 10 sample MRI images for demonstration and testing.

## Main Components

1. **Data Input:** Brain MRI images from the BraTS 2020 dataset, through image upload or sample MRI selection.

2. **Preprocessing:** Converts MRI images into grayscale, resizes them to 128 × 128 pixels, and normalizes pixel values.

3. **Self-Supervised Learning:** Learns useful image representations through self-supervised pretraining.

4. **U-Net Segmentation:** Uses the SSL-pretrained U-Net model to predict and segment tumor regions.

5. **Tumor Analysis:** Calculates predicted tumor pixel count and segmented tumor area.

6. **Explainable AI:** Uses Grad-CAM to visualize image regions influencing model predictions.

7. **Uncertainty Analysis:** Estimates pixel-wise prediction uncertainty and derives confidence metrics.

8. **Dashboard:** Displays MRI images, segmentation masks, overlays, tumor analysis results, Grad-CAM visualizations, and uncertainty maps through Streamlit.

# 5. Tech Stack

| Category | Technologies |

1. Programming Language -> Python 

2. Deep Learning -> TensorFlow, Keras 

3. Model Architecture -> U-Net 

4. Learning Approach -> Self-Supervised Learning 

5. Explainable AI -> Grad-CAM 

6. Image Processing -> NumPy, Pillow, Matplotlib 

7. Data Processing -> h5py 

8. Frontend / Dashboard -> Streamlit 

9. Development Tools -> VS Code, Git, GitHub 

## Technologies & Dependencies

The project uses the following Python libraries and frameworks for deep learning, MRI image processing, model evaluation, and dashboard development.

| Technology | Version | Purpose |

1. Python -> 3.13.5 -> Core programming language.

2. Streamlit -> 1.55.0 -> Interactive web dashboard.

3. TensorFlow -> 2.21.0 ->   Deep learning and U-Net model development. 

4. NumPy -> 2.1.3 -> Numerical computations and array operations.

5. Matplotlib -> 3.11.0 -> MRI visualization and result plotting.

6. Pillow -> 12.1.1 -> Image processing. 

7. h5py -> 3.14.0 -> HDF5 dataset handling.

8. Scikit-learn -> 1.8.0 -> Dataset splitting and machine learning utilities.

##  Installation & Setup

Follow these steps to run the Brain Tumor Intelligence Platform locally.

### Prerequisites

- Python 3.13.5
- Git
- Internet connection for initial dependency installation
- Access to the private GitHub repository

### 1. Clone the Repository

```bash
git clone https://github.com/Sahilsoitkar/Brain-Tumor-Segmentation-Using-Self_Supervised_learning.git
```

### 2. Navigate to the Project Directory

```bash
cd Brain-Tumor-Segmentation-Using-Self_Supervised_learning
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

**Note:** The trained model files are included in the `Models/` directory. The complete BraTS 2020 training dataset is not included in this repository.


## 6. Implementation Workflow

# Step 1: Dataset Collection
Collected brain MRI data containing images and corresponding tumor annotations for model development and evaluation.

Reason: To provide the model with MRI samples and ground-truth information for segmentation training and evaluation.

# Step 2: Data Preprocessing
Loaded MRI images, normalized pixel values, resized images to 128 × 128, and prepared them for model input.

Also implemented MAT-to-JPG conversion to make dataset images accessible through the dashboard.

Reason: To maintain consistent image dimensions and pixel-value ranges.

# Step 3: Self-Supervised Pretraining
Implemented a self-supervised learning stage to learn useful features from MRI images before the segmentation task.

Reason: To explore whether pretraining could improve segmentation performance compared with training from scratch.

# Step 4: U-Net Model Development
Developed the U-Net segmentation pipeline and used the learned representations from SSL pretraining for the segmentation task.

Reason: U-Net is suitable for pixel-level image segmentation and identifying spatial tumor regions.

# Step 5: Model Evaluation
Evaluated and compared the normal U-Net and SSL-pretrained U-Net using Dice Score.

Results:
- Normal U-Net: 77.37%
- SSL Pretrained U-Net: 79.30%

Reason: To measure segmentation performance and evaluate the contribution of SSL pretraining.

# Step 6: Tumor Segmentation and Analysis
Implemented binary tumor mask generation, tumor pixel counting, and tumor area percentage calculation.

Reason: To provide measurable information about the predicted tumor region.

# Step 7: Explainable AI Integration
Integrated Grad-CAM to generate attention heatmaps and overlay them on MRI images.

Reason: To visualize image regions influencing the model's predictions.

# Step 8: Prediction Uncertainty Analysis
Implemented pixel-wise uncertainty estimation and derived confidence and uncertainty metrics.

Reason: To understand how certain or uncertain the model's segmentation predictions are.

# Step 9: Streamlit Dashboard Development
Built an interactive dashboard to upload MRI images and visualize segmentation results, tumor analysis, Grad-CAM heatmaps, and uncertainty maps.

Reason: To make the trained model accessible through a user-friendly interface.

# Step 10: Testing and Validation
Generated 10 MRI test images from the dataset and tested the dashboard model separately.

Reason: To verify model loading, prediction execution, and analysis output.

# 7. Use Cases

-Brain MRI Analysis:-Provides AI-assisted segmentation of suspected brain tumor regions in MRI images.
- Tumor Region Visualization:- Displays predicted segmentation masks and tumor area measurements.
- Model Explainability:- Uses Grad-CAM to visualize image regions influencing model predictions.
- Prediction Uncertainty:- Highlights uncertain regions through uncertainty maps and pixel-wise confidence analysis.
- AI Research & Education:- Demonstrates the application of self-supervised learning and deep learning in medical image segmentation.
- Model Performance Comparison:- Compares baseline U-Net and SSL-based U-Net segmentation performance using Dice Score and IoU.

# 8. Model Performance

The baseline U-Net and Self-Supervised Learning (SSL)-based U-Net were evaluated using Dice Score and Intersection over Union (IoU).

| Evaluation Metric | Baseline U-Net | SSL-Based U-Net |

| Dice Score | 77.37% | **79.30%** |
| IoU | 63.10% | **65.70%** |

## Performance Improvement

- Dice Score: Improved by 1.93 percentage points.
- IoU: Improved by 2.60 percentage points.

The results show that incorporating self-supervised learning improved segmentation performance compared with the baseline U-Net.

##  Deployment

The Brain Tumor Intelligence Platform has been successfully deployed on **Streamlit Community Cloud**, providing an interactive web-based experience for exploring brain tumor segmentation, Grad-CAM explainability, and uncertainty analysis.

## Security & Data Privacy

- Sensitive credentials, API keys, passwords, and environment files are excluded from version control.
- Local datasets and generated output files are excluded from the GitHub repository.
- The source-code repository is maintained privately.
- The project portfolio repository contains selected documentation, architecture, screenshots, and project results.
- No private patient information or confidential personal data is intended to be shared.

## Disclaimer

The sample MRI images provided in this project are intended for demonstration and educational purposes only. The segmentation results are experimental and must not be used for clinical diagnosis or medical decision-making.

# 9. Future Improvements

- **Advanced Deep Learning Models:** Explore Transformer-based architectures and advanced segmentation networks.
- **Larger Dataset Evaluation:** Validate model performance on additional brain MRI datasets.
- **Model Optimization:** Improve segmentation accuracy, inference speed, and computational efficiency.
- **Enhanced Explainability:** Explore additional Explainable AI techniques for better model interpretability.
- **Deployment Optimization:** Improve cloud deployment, application performance, and accessibility.
- **Advanced Visualization:** Introduce interactive 3D MRI visualization and tumor analysis.

# 10. Author

**Sahil Soitkar**

B.Tech Graduate in Artificial Intelligence | 2026

Interested in Artificial Intelligence, Machine Learning, Deep Learning, Computer Vision, and Generative AI.

- GitHub: [Sahilsoitkar](https://github.com/Sahilsoitkar)