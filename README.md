# Brain Tumor Classification and Segmentation System (Major Project)

This repository contains a comprehensive deep learning and quantum-classical hybrid system for brain tumor classification and segmentation from MRI scans. It also features a web application providing a user interface for inference and a medical FAQ chatbot.

## Overview

The project provides an end-to-end pipeline for:
1. **Classification:** Categorizing brain tumors into three classes (Meningioma, Glioma, Pituitary) using classical Deep Learning (ResNet18) and Hybrid Quantum-Classical Neural Networks (CNN + QNN).
2. **Segmentation:** Identifying and extracting the exact tumor region using a U-Net architecture.
3. **Web API:** A FastAPI-based backend to serve model inferences and handle image preprocessing.
4. **Chatbot:** An intelligent, embedding-based Q&A system for providing specific information about different tumor types.

## Features

- **Multiple AI Models:**
  - `ResNet18` for fast, classical classification.
  - `Hybrid CNN-QNN` (Quantum Neural Networks via PennyLane) with multiple layers for advanced quantum-assisted classification.
  - `U-Net` for precise pixel-wise tumor segmentation.
- **FastAPI Web Application:**
  - `/predict`: Endpoint that accepts `.mat` MRI files, processes them, runs inference with the selected model, and returns predictions with a base64 image preview.
  - `/chat`: NLP-powered chatbot endpoint that uses `SentenceTransformer` (`all-MiniLM-L6-v2`), Cosine Similarity, and Maximum Marginal Relevance (MMR) to retrieve the most relevant answers from tumor-specific knowledge bases.
- **Support for `.mat` files:** Direct ingestion of MATLAB format datasets containing `cjdata` (images, masks, labels, and Patient IDs).

## Project Workflow

The following diagrams illustrate the core training and application inference workflows.

### 1. Training Workflow

```mermaid
graph TD
    subgraph Dataset
        A[(MRI Dataset .mat files)]
    end

    subgraph Training Scripts
        B[train.py <br/> ResNet18 Classification]
        C[train_u_net.py <br/> U-Net Segmentation]
        D[Hybrid CNN+QNN <br/> Quantum Classification]
    end

    subgraph Outputs
        E((best_model.pth))
        F((unet_512_best.pth))
        G((cnn_qnn_best.pth))
    end

    A --> B
    A --> C
    A --> D
    
    B --> E
    C --> F
    D --> G
```

### 2. Application & API Workflow

```mermaid
graph TD
    User([User / Client])
    
    subgraph FastAPI Backend
        API_Predict[POST /predict]
        API_Chat[POST /chat]
        
        Prep[Image Preprocessing <br/> Tensor Normalization]
        Models{Model Selection <br/> ResNet18 / Hybrid QNN}
        
        NLP[SentenceTransformer <br/> Embedding]
        Search[Cosine Similarity & MMR]
    end
    
    subgraph Knowledge Base
        FAQ[(Tumor FAQs JSON)]
    end

    User -- Uploads .mat file --> API_Predict
    API_Predict --> Prep
    Prep --> Models
    Models -- Inference --> Results[Class Prediction & Probabilities]
    Results --> User

    User -- Asks Tumor Question --> API_Chat
    API_Chat --> NLP
    NLP --> Search
    Search -- Retrieves best match --> FAQ
    FAQ -- Answer --> User
```

## Directory Structure

- `Major_project/`
  - `train.py`: Script for training the ResNet18 classification model.
  - `train_u_net.py`: Script for training the U-Net segmentation model.
  - `evaluate_models.py`: Script to evaluate classification performance.
  - `webapp/main.py`: The FastAPI application code serving the models and chatbot.
  - `*.json`: Knowledge base files for the Chatbot (Glioma, Meningioma, Pituitary).
  - `requirements.txt`: Python package dependencies.
  
## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd Major_project
   ```

2. **Install Dependencies:**
   Make sure you have Python installed, then install the required libraries:
   ```bash
   pip install -r Major_project/requirements.txt
   pip install -r Major_project/webapp/requirements.txt
   ```

3. **Run the Web Application:**
   ```bash
   cd Major_project/webapp
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```
   *The API will be available at `http://localhost:8000`.*
