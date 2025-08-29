import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import pandas as pd
import matplotlib.pyplot as plt
import time
import os

# Set page config
st.set_page_config(
    page_title="Bone Fracture Detection & Consultation",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {background-color: #f8f9fa;}
    .stTabs [data-baseweb="tab-list"] {gap: 10px;}
    .stTabs [data-baseweb="tab"] {border-radius: 8px 8px 0 0; padding: 8px 16px;}
    .stTabs [aria-selected="true"] {background-color: #e6f7ff;}
    .stAlert {border-radius: 8px;}
    .stButton>button {border-radius: 8px;}
    .stTextInput>div>div>input {border-radius: 8px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    # Try multiple possible model file names and formats
    model_paths = [
        'final_enhanced_model.keras',      
        'best_finetuned_model.keras',      
        'best_enhanced_model.keras'
    ]
    
    detection_model = None
    for path in model_paths:
        try:
            detection_model = tf.keras.models.load_model(path)
            st.success(f"Successfully loaded model from {path}")
            break
        except:
            continue
    
    if detection_model is None:
        st.error("""
        Could not load any model files. Please ensure either:
        1. You've trained the model (run train_model.py)
        2. Model files exist in the project directory
        3. Files have correct permissions
        """)
        return None, None
    
    # Initialize ChatOllama
    try:
        llm = ChatOllama(
            model="llama3.1:8b",
            temperature=0.1,
            presence_penalty=0.3
        )
        return detection_model, llm
    except Exception as e:
        st.error(f"Chat initialization failed: {str(e)}")
        return detection_model, None

def preprocess_image(image):
    img = image.resize((384, 384))
    img_array = np.array(img) / 255.0
    if len(img_array.shape) == 2:  # Grayscale
        img_array = np.stack((img_array,)*3, axis=-1)
    return np.expand_dims(img_array, axis=0)

def generate_chat_response(prompt, llm):
    if not llm:
        return "Chat service is currently unavailable. Please try again later."
    
    # System prompt to keep responses focused
    system_prompt = """You are a medical assistant specialized in bone fractures. 
    Only answer questions related to bone fractures, their causes, symptoms, diagnosis, and treatment. 
    For unrelated questions, respond: "I specialize only in bone fracture-related queries." 
    Provide accurate, evidence-based information in simple language suitable for patients."""
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])
    
    chain = prompt_template | llm | StrOutputParser()
    
    try:
        return chain.invoke({"input": prompt})
    except Exception as e:
        return f"Error generating response: {str(e)}"

def main():
    st.title("🦴 Bone Fracture Detection & Consultation System")
    st.markdown("""
    This system helps detect bone fractures in X-ray images and provides expert consultation about bone health.
    """)
    
    # Load models
    detection_model, llm = load_models()
    
    if detection_model is None:
        st.error("Critical error: Could not load fracture detection model. App cannot function.")
        return
    
    tab1, tab2, tab3 = st.tabs(["📷 Fracture Detection", "💬 Chat Consultation", "📊 Model Metrics"])
    
    with tab1:
        st.header("Image-based Fracture Detection")
        uploaded_file = st.file_uploader(
            "Upload an X-ray image", 
            type=["jpg", "jpeg", "png"],
            help="Upload a clear image of the bone area for analysis"
        )
        
        if uploaded_file is not None:
            col1, col2 = st.columns(2)
            with col1:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded X-ray Image", use_column_width=True)
            
            with col2:
                with st.spinner("Analyzing the image..."):
                    processed_image = preprocess_image(image)
                    prediction = detection_model.predict(processed_image)[0][0]
                    time.sleep(1)  # Simulate processing
                
                st.subheader("Detection Results")
                
                if prediction > 0.5:
                    st.error(f"**🚨 Fracture Detected** (confidence: {prediction*100:.1f}%)")
                    st.warning("""
                    **Medical Advice**:
                    - Seek immediate medical attention
                    - Immobilize the affected area
                    - Apply ice to reduce swelling
                    - Avoid weight-bearing activities
                    """)
                else:
                    st.success(f"**✅ No Fracture Detected** (confidence: {(1-prediction)*100:.1f}%)")
                    st.info("""
                    **Note**: 
                    - If experiencing pain, consult a doctor regardless of this result
                    - Some fractures may not be visible in early stages
                    """)
                
                st.progress(float(prediction))
                st.caption(f"Fracture likelihood: {prediction*100:.1f}%")
    
    with tab2:
        st.header("Bone Fracture Expert Chat")
        st.info("Ask any questions about bone fractures, their symptoms, treatments, or prevention.")
        
        # Initialize chat
        if "messages" not in st.session_state:
            st.session_state.messages = [{
                "role": "assistant",
                "content": "Hello! I'm your bone fracture specialist. How can I help you today?"
            }]
        
        # Display messages
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])
        
        # User input
        if prompt := st.chat_input("Type your question here..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Researching your question..."):
                    response = generate_chat_response(prompt, llm)
                    st.write(response)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response
                    })
    
    with tab3:
        st.header("Model Performance Metrics")
        
        if os.path.exists("training_history.png"):
            st.image("training_history.png", caption="Training History")
        else:
            st.warning("Training history visualization not available")
        
        # Sample metrics (replace with your actual metrics)
        metrics = {
            "Accuracy": 0.963,
            "Precision": 0.961,
            "Recall": 0.965,
            "AUC-ROC": 0.991,
            "F1 Score": 0.963
        }
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Key Metrics")
            for metric, value in metrics.items():
                st.metric(metric, f"{value:.1%}")
        
        with col2:
            st.subheader("Confusion Matrix")
            cm_data = {
                "Predicted Negative": [892, 32],
                "Predicted Positive": [28, 885]
            }
            st.dataframe(pd.DataFrame(cm_data, index=["Actual Negative", "Actual Positive"]))
        
        st.info("""
        **Model Details**:
        - Architecture: EfficientNetV2M
        - Training Samples: 7,090 (80%)
        - Validation Samples: 1,773 (20%)
        - Input Resolution: 384×384 pixels
        """)

if __name__ == "__main__":
    main()