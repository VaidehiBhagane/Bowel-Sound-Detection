import tensorflow as tf
import streamlit as st
from huggingface_hub import hf_hub_download
from config import HF_REPO_ID, HF_MODEL_FILENAME
from utils.logger import setup_logger

logger = setup_logger("ModelLoader")


@st.cache_resource
def load_model():
    """
    Load trained bowel sound model from Hugging Face.
    """
    try:
        logger.info("Downloading model from Hugging Face Hub")

        model_path = hf_hub_download(
            repo_id="vaidehibh/crnn_model",
            filename="crnn_best.keras",
            repo_type="model"
        )

        logger.info("Loading TensorFlow model")
        model = tf.keras.models.load_model(model_path)

        logger.info("Model loaded successfully")
        return model

    except Exception as e:
        logger.exception("Failed to load model")
        st.error("❌ Failed to load the ML model. Please try again later.")
        raise e
