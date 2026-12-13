import json
import streamlit as st
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import os
import copy
import time

# --- CONFIGURATION ---
# Standard Recycling Prices (Estimated per KG)
PRICE_CATALOG = {
   'cardboard': 8.0,   # ₹ per kg
    'glass': 2.0,
    'metal': 13.0,
    'paper': 2.5,
    'plastic': 9.0,
    'trash': 0.0
}

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- HELPER FUNCTIONS ---

def get_transforms():
    """Standard ResNet transforms."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def load_full_dataset(data_dir):
    """Loads the dataset from folder."""
    try:
        full_dataset = datasets.ImageFolder(data_dir, transform=get_transforms())
        return full_dataset
    except FileNotFoundError:
        return None

def initialize_resnet(num_classes):
    """Loads ResNet50 and modifies the final layer."""
    model = models.resnet50(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model.to(device)

def plot_confusion_matrix(y_true, y_pred, classes):
    """Generates a heatmap for the confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    return fig

def plot_training_history(train_acc, val_acc, train_loss, val_loss):
    """Plots accuracy and loss charts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(train_acc, label='Train Acc')
    ax1.plot(val_acc, label='Val Acc')
    ax1.set_title("Accuracy over Epochs")
    ax1.legend()
    
    ax2.plot(train_loss, label='Train Loss')
    ax2.plot(val_loss, label='Val Loss')
    ax2.set_title("Loss over Epochs")
    ax2.legend()
    
    return fig

# --- UI & MAIN LOGIC ---

st.set_page_config(page_title="EcoSort: AI Recycler", layout="wide")

st.title("♻️ Trash2Cash: Image-Based Waste Classification and Value Prediction ")
st.markdown("Uses **ResNet50**, **5-Fold CV**, and **Price Estimation**.")

# Sidebar for Settings
with st.sidebar:
    st.header("Configuration")
    data_path = st.text_input("Dataset Path", "dataset")
    epochs = st.number_input("Epochs per Fold", min_value=1, value=3)
    batch_size = st.number_input("Batch Size", value=16)
    lr = st.number_input("Learning Rate", value=0.001, format="%.4f")
    
    st.info(f"Running on: **{device}**")

# Tabs for Workflow
tab1, tab2 = st.tabs(["🧠 Train & Analyze", "⚖️ Detect & Price"])

# --- TAB 1: TRAINING ---
with tab1:
    st.header("Model Training (80-20 Split + 5-Fold CV)")
    
    if st.button("Start Training Pipeline"):
        dataset = load_full_dataset(data_path)
        
        if dataset is None:
            st.error(f"Could not find dataset at '{data_path}'. Please check structure.")
        else:
            class_names = dataset.classes
            num_classes = len(class_names)
            st.success(f"Loaded {len(dataset)} images. Classes: {class_names}")

            # 1. Split 80% Train (for CV) and 20% Final Test
            train_idx, test_idx = train_test_split(
                np.arange(len(dataset)), 
                test_size=0.2, 
                random_state=42, 
                stratify=dataset.targets
            )

            st.write("---")
            st.subheader("Phase 1: 5-Fold Cross Validation on Training Set (80%)")
            
            # K-Fold Setup
            k_folds = 5
            kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
            
            # Metrics storage
            fold_results = []
            progress_bar = st.progress(0)
            
            # We operate only on the 80% Train Index
            train_subset_indices = np.array(train_idx)
            
            for fold, (cv_train_idx_local, cv_val_idx_local) in enumerate(kfold.split(train_subset_indices)):
                st.write(f"**Running Fold {fold+1}/{k_folds}...**")
                
                # Map local indices back to global dataset indices
                global_train_ids = train_subset_indices[cv_train_idx_local]
                global_val_ids = train_subset_indices[cv_val_idx_local]
                
                train_sub = SubsetRandomSampler(global_train_ids)
                val_sub = SubsetRandomSampler(global_val_ids)
                
                train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sub)
                val_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_sub)
                
                # Init Model for this fold
                model = initialize_resnet(num_classes)
                criterion = nn.CrossEntropyLoss()
                optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
                
                # Training Loop for Fold
                for epoch in range(epochs):
                    model.train()
                    running_loss = 0.0
                    for inputs, labels in train_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        optimizer.step()
                        running_loss += loss.item()
                
                # Validation for Fold
                model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for inputs, labels in val_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        _, predicted = torch.max(outputs.data, 1)
                        total += labels.size(0)
                        correct += (predicted == labels).sum().item()
                
                acc = 100 * correct / total
                fold_results.append(acc)
                st.text(f"Fold {fold+1} Accuracy: {acc:.2f}%")
                progress_bar.progress((fold + 1) / k_folds)

            st.success(f"5-Fold CV Completed. Average Accuracy: {np.mean(fold_results):.2f}%")

            # 2. Final Training on Full 80% & Testing on 20%
            st.write("---")
            st.subheader("Phase 2: Final Training & Evaluation (Test Set)")
            
            # Train on full 80%
            final_train_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(train_idx))
            final_test_loader = DataLoader(dataset, batch_size=batch_size, sampler=SubsetRandomSampler(test_idx))
            
            final_model = initialize_resnet(num_classes)
            optimizer = optim.SGD(final_model.parameters(), lr=lr, momentum=0.9)
            criterion = nn.CrossEntropyLoss()
            
            train_acc_hist, val_acc_hist, train_loss_hist, val_loss_hist = [], [], [], []
            
            status_text = st.empty()
            
            for epoch in range(epochs):
                status_text.text(f"Training Final Model Epoch {epoch+1}/{epochs}...")
                final_model.train()
                epoch_loss = 0
                correct = 0
                total = 0
                
                for inputs, labels in final_train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    outputs = final_model(inputs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                
                train_acc_hist.append(100 * correct / total)
                train_loss_hist.append(epoch_loss / len(final_train_loader))
                
                # Validate on Test Set immediately for chart
                final_model.eval()
                v_correct = 0
                v_total = 0
                v_loss = 0
                with torch.no_grad():
                    for inputs, labels in final_test_loader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = final_model(inputs)
                        loss = criterion(outputs, labels)
                        v_loss += loss.item()
                        _, predicted = torch.max(outputs.data, 1)
                        v_total += labels.size(0)
                        v_correct += (predicted == labels).sum().item()
                
                val_acc_hist.append(100 * v_correct / v_total)
                val_loss_hist.append(v_loss / len(final_test_loader))

            # Save model state
            torch.save(final_model.state_dict(), "recycling_resnet50.pth")
            # Save the list of classes to a JSON file
            with open("class_names.json", "w") as f:
                json.dump(class_names, f)
            
            st.session_state['model'] = final_model
            st.session_state['classes'] = class_names
            
            st.success("Final Model and Class Labels Saved!") # Updated message
            
            # Charts
            st.pyplot(plot_training_history(train_acc_hist, val_acc_hist, train_loss_hist, val_loss_hist))
            
            # Confusion Matrix
            all_preds = []
            all_labels = []
            with torch.no_grad():
                for inputs, labels in final_test_loader:
                    inputs = inputs.to(device)
                    outputs = final_model(inputs)
                    _, predicted = torch.max(outputs, 1)
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.numpy())
            
            final_acc = accuracy_score(all_labels, all_preds)
            st.metric("Final Test Set Accuracy", f"{final_acc*100:.2f}%")
            
            st.subheader("Confusion Matrix")
            st.pyplot(plot_confusion_matrix(all_labels, all_preds, class_names))



# --- TAB 2: INFERENCE ---
with tab2:
    st.header("Identify & Price")
    
    # 1. Try to load model if it's not in session but files exist on disk
    if 'model' not in st.session_state:
        if os.path.exists("recycling_resnet50.pth") and os.path.exists("class_names.json"):
            try:
                # Load Classes
                with open("class_names.json", "r") as f:
                    saved_classes = json.load(f)
                
                # Initialize Architecture
                loaded_model = initialize_resnet(len(saved_classes))
                
                # Load Weights
                loaded_model.load_state_dict(torch.load("recycling_resnet50.pth", map_location=device))
                loaded_model.eval()
                
                # Update Session State
                st.session_state['model'] = loaded_model
                st.session_state['classes'] = saved_classes
                st.info("Model loaded from disk successfully.")
            except Exception as e:
                st.error(f"Error loading saved model: {e}")

    uploaded_file = st.file_uploader("Upload Waste Image", type=["jpg", "png", "jpeg"])
    weight = st.number_input("Weight of item (kg)", min_value=0.0, value=0.5, step=0.1)
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        
        image = Image.open(uploaded_file).convert('RGB')
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Check if model is loaded (either from training just now, or from disk)
        if 'model' in st.session_state:
            model = st.session_state['model']
            classes = st.session_state['classes']
            
            # --- PREDICTION LOGIC ---
            transform = get_transforms()
            img_t = transform(image).unsqueeze(0).to(device)
            
            model.eval()
            with torch.no_grad():
                outputs = model(img_t)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                conf, preds = torch.max(probs, 1)
                
            pred_class = classes[preds.item()]
            confidence = conf.item() * 100
            
            # --- PRICE LOGIC ---
            unit_price = PRICE_CATALOG.get(pred_class, 0.0)
            est_value = unit_price * weight
            
            with col2:
                st.subheader(f"Prediction: {pred_class.upper()}")
                st.progress(confidence / 100)
                st.write(f"Confidence: **{confidence:.2f}%**")
                
                st.write("---")
                st.metric(label="Estimated Recycling Value", value=f"₹{est_value:.2f}", delta=f"{weight} kg @ ₹{unit_price}/kg")
                
                if pred_class == "trash":
                    st.warning("This item is likely not recyclable.")
                else:
                    st.success(f"Great! Recycle this in the {pred_class} bin.")
        else:
            st.warning("No model found! Please go to 'Train & Analyze' and click 'Start Training' first.")
            