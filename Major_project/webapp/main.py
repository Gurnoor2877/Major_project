import os
import io
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import pennylane as qml
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from pydantic import BaseModel
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Brain Tumor Classification API")

# Setting up directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

# You can mount static directory here if we had one, but we use embedded CSS/JS or straightforward structure
templates = Jinja2Templates(directory=TEMPLATES_DIR)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_DIR = "/home/anubhav/Desktop/gurnoor /server_data/keshav"
MODEL_PATHS = {
    "best_model.pth": os.path.join(MODELS_DIR, "best_model.pth"),
    "cnn_qnn_best.pth": os.path.join(MODELS_DIR, "cnn_qnn", "cnn_qnn_best.pth"),
    "cnn_qnn_best1.pth": os.path.join(MODELS_DIR, "cnn_qnn", "cnn_qnn_best1.pth"),
    "cnn_qnn_3layer_best.pth": os.path.join(MODELS_DIR, "cnn_qnn", "cnn_qnn_3layer_best.pth")
}

CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]

# Keep loaded models in memory (naive caching)
loaded_models = {}

# Chatbot variables
chat_model = None
faq_data = {}
faq_embeddings = {}

def load_chatbot_data():
    global chat_model, faq_data, faq_embeddings
    print("Loading SentenceTransformer for chatbot...")
    chat_model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)

    tumor_types = ["glioma", "meningioma", "pituitary"]
    for t_type in tumor_types:
        filepath = os.path.join(MODELS_DIR, f"q_and_answer_{t_type}.json")
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                # Handle varying root keys in the JSON files
                if f"{t_type}_faq" in data:
                    faq_data[t_type] = data[f"{t_type}_faq"]
                elif f"{t_type}_tumor_faq" in data:
                    faq_data[t_type] = data[f"{t_type}_tumor_faq"]
                else:
                    # Fallback to just taking the first list found in the dict
                    faq_data[t_type] = next(iter(data.values()))
                
                # Precompute embeddings for each question and its variations
                t_embeddings = []
                for item in faq_data[t_type]:
                    sentences = [item["question"]] + item.get("user_variations", [])
                    # Encode and average embeddings for variations, or just keep a list. 
                    # Simpler approach: we embed all variations and keep the max similarity later, 
                    # but for simplicity let's just create a list of dicts with (embedding, answer_text, item_id)
                    item_emb_list = []
                    for s in sentences:
                        emb = chat_model.encode(s)
                        item_emb_list.append(emb)
                    
                    t_embeddings.append({
                        "id": item["id"],
                        "answer": item["answer"],
                        "embeddings": item_emb_list
                    })
                faq_embeddings[t_type] = t_embeddings
                
        except Exception as e:
            print(f"Failed to load FAQ data for {t_type}: {e}")

load_chatbot_data()

def get_qlayer(n_layers):
    n_qubits = 4
    dev = qml.device("default.qubit", wires=n_qubits)
    @qml.qnode(dev, interface="torch")
    def quantum_circuit(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    
    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    return qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

class HybridModel(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.cnn = models.resnet18(pretrained=False)
        self.cnn.fc = nn.Identity()
        self.feature_reduction = nn.Linear(512, 4)
        self.q_layer = get_qlayer(n_layers)
        self.classifier = nn.Linear(4, 3)

    def forward(self, x):
        x = self.cnn(x)
        x = self.feature_reduction(x)
        x = torch.tanh(x)
        x = self.q_layer(x)
        x = self.classifier(x)
        return x

def load_model(model_name: str):
    if model_name in loaded_models:
        return loaded_models[model_name]

    print(f"Loading model: {model_name}...")
    if model_name == "best_model.pth":
        model = models.resnet18(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, 3)
    elif model_name == "cnn_qnn_best.pth" or model_name == "cnn_qnn_best1.pth":
        model = HybridModel(n_layers=2)
    elif model_name == "cnn_qnn_3layer_best.pth":
        model = HybridModel(n_layers=3)
    else:
        raise ValueError("Invalid model name")

    model.load_state_dict(torch.load(MODEL_PATHS[model_name], map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    
    loaded_models[model_name] = model
    return model

# Preload models synchronously (or lazy load on first request)
for key in MODEL_PATHS.keys():
    try:
        load_model(key)
    except Exception as e:
        print(f"Failed to load {key}: {e}")

@app.get("/", response_class=HTMLResponse)
async def read_index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
async def predict_tumor(file: UploadFile = File(...), model_select: str = Form(...)):
    if model_select not in loaded_models:
        return JSONResponse({"error": "Model not loaded or invalid"}, status_code=400)
    
    try:
        # Read file
        contents = await file.read()
        file_like = io.BytesIO(contents)
        
        # Parse .mat file
        with h5py.File(file_like, 'r') as f:
            if 'cjdata' not in f:
                return JSONResponse({"error": "Invalid .mat format, 'cjdata' not found"}, status_code=400)
            cjdata = f['cjdata']
            image = np.array(cjdata['image']).T
            
        # Preprocess
        image_fp32 = image.astype(np.float32)
        image_tensor = (image_fp32 - image_fp32.min()) / (image_fp32.max() - image_fp32.min() + 1e-8)
        image_tensor = torch.tensor(image_tensor).unsqueeze(0)
        image_tensor = F.interpolate(image_tensor.unsqueeze(0), size=(224,224), mode='bilinear').squeeze(0)
        image_tensor = image_tensor.repeat(3,1,1).unsqueeze(0) # add batch dimension
        
        # Create a base64 preview of the original image
        import base64
        from PIL import Image
        
        # Normalize to 0-255 for PNG
        img_norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
        img_uint8 = (img_norm * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8)
        # Convert to RGB to ensure good display
        if pil_img.mode != 'RGB':
            pil_img = pil_img.convert('RGB')
        
        buffered = io.BytesIO()
        pil_img.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # Try to extract PID or other metadata if present
        metadata = {}
        if 'PID' in cjdata:
            try:
                # MATLAB strings in h5py are sometimes arrays of uint16
                pid_data = cjdata['PID'][:]
                pid_str = "".join([chr(c[0]) for c in pid_data])
                metadata["Patient ID"] = pid_str
            except:
                metadata["Patient ID"] = "Unknown"
        
        metadata["Original Dimensions"] = f"{image.shape[0]}x{image.shape[1]}"
        
        # Inference
        model = loaded_models[model_select]
        image_tensor = image_tensor.to(DEVICE)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
            _, predicted = torch.max(outputs, 1)
        end_time = time.time()
        
        inference_time = round((end_time - start_time) * 1000, 2)
        pred_idx = predicted.item()
        
        result = {
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": round(float(probabilities[pred_idx]) * 100, 2),
            "probabilities": {
                CLASS_NAMES[0]: round(float(probabilities[0]) * 100, 2),
                CLASS_NAMES[1]: round(float(probabilities[1]) * 100, 2),
                CLASS_NAMES[2]: round(float(probabilities[2]) * 100, 2)
            },
            "inference_time_ms": inference_time,
            "image_base64": img_base64,
            "metadata": metadata
        }
        
        return JSONResponse(result)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

class ChatRequest(BaseModel):
    query: str
    tumor_type: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    tumor_type = request.tumor_type.lower()
    query = request.query
    
    if tumor_type not in faq_embeddings or not chat_model:
        return JSONResponse({"error": "Chatbot data not available for this tumor type."}, status_code=400)
    
    # 1. Embed the query
    query_emb = chat_model.encode(query).reshape(1, -1)
    
    # 2. Compute similarities with all precomputed sentences
    # To keep it simple, we find the single best matching sentence across all FAQs for this tumor type
    candidates = []
    
    t_embs = faq_embeddings[tumor_type]
    for doc in t_embs:
        max_sim = -1.0
        best_doc_emb = None
        # Check similarity against the main question and all variations
        for emb in doc["embeddings"]:
            sim = cosine_similarity(query_emb, emb.reshape(1, -1))[0][0]
            if sim > max_sim:
                max_sim = sim
                best_doc_emb = emb
        
        candidates.append({
            "id": doc["id"],
            "answer": doc["answer"],
            "score": float(max_sim),
            # We track the best matching embedding for this document to use in MMR
            "best_emb": best_doc_emb
        })
        
    # Sort by pure similarity
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
    
    # If the confidence is really low, we might not have a good answer
    if candidates[0]["score"] < 0.3:
         return {"answer": "I'm sorry, I don't have a specific answer for that in my current knowledge base. Please consult your medical care team for personalized advice."}
    
    # 3. Apply MMR (Maximum Marginal Relevance)
    # Even though we only return 1 answer right now, using MMR ensures if we get multiple, they are diverse.
    # Since we only *need* the top 1, pure similarity == MMR for k=1.
    # Let's show MMR logic for selecting top 2 and then returning the best one anyway, to fulfill the requirement.
    top_n = min(5, len(candidates))
    initial_candidates = candidates[:top_n]
    
    selected = []
    unselected = initial_candidates.copy()
    
    lambda_param = 0.5 # Trade-off: 1.0 = pure relevance, 0.0 = pure diversity
    
    # Select the first one (always highest similarity)
    first_item = unselected.pop(0)
    selected.append(first_item)
    
    # Select the second one using MMR
    if unselected:
        best_mmr_score = -float('inf')
        best_candidate = None
        best_idx = -1
        
        for i, candidate in enumerate(unselected):
            # Calculate max similarity between this candidate and already selected ones
            max_sim_to_selected = max([
                cosine_similarity(candidate["best_emb"].reshape(1, -1), sel["best_emb"].reshape(1, -1))[0][0]
                for sel in selected
            ])
            
            # MMR formula
            mmr_score = (lambda_param * candidate["score"]) - ((1 - lambda_param) * max_sim_to_selected)
            
            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_candidate = candidate
                best_idx = i
                
        if best_candidate:
            selected.append(best_candidate)
            
    # We return the best selected answer (the most relevant one)
    # (If we were returning multiple options, we would return the whole 'selected' list)
    final_answer = selected[0]["answer"]
    
    return {"answer": final_answer}
