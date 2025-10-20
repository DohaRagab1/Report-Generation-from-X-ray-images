import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from transformers import AutoTokenizer
import torch
import torch.nn as nn


class LSTMDecoder(nn.Module):
    def __init__(self, feature_dim, embedding_dim, hidden_dim, vocab_size, num_layers=1, dropout=0.5):
        super(LSTMDecoder, self).__init__()
        
        # A linear layer that projects the image features into the same dimension as the word embeddings (embedding_dim)
        self.feature_project = nn.Linear(feature_dim, embedding_dim)
        
        # Word embedding layer for input text
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Bidirectional LSTM decoder with dropout
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, 
                            bidirectional=False, dropout=dropout)
        
        # Final output layer to predict the next word (since LSTM is bidirectional, hidden_dim is doubled)
        self.fc = nn.Linear(hidden_dim * 1, vocab_size)  # Multiply by 2 for bidirectional
        
        # Dropout layer after the LSTM to reduce overfitting
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, image_features, captions):
        # This linear layer transforms the image features into the same dimensional space as the word embeddings
        # Adds an extra dimension to the image features to represent the sequence dimension (LSTMs work on sequences).
        # Now the image features are treated as the "first token" in the sequence for the LSTM.
        image_features = self.feature_project(image_features).unsqueeze(1)  # Add sequence dimension
            
        embeddings = self.embedding(captions)
        embeddings = torch.cat((image_features, embeddings), dim=1)
        
        # Pass through LSTM
        lstm_out, _ = self.lstm(embeddings)
        
        # Apply dropout
        lstm_out = self.dropout(lstm_out)
        
        # Output word prediction from LSTM hidden state
        outputs = self.fc(lstm_out)
        
        return outputs

# Load the models and tokenizer
@st.cache(allow_output_mutation=True)
def load_models():
    # Load CheXNet model
    chexnet_model = models.densenet121(pretrained=False)
    chexnet_model.classifier = torch.nn.Identity()
    chexnet_model.load_state_dict(torch.load(r'/checkpoint/chexnet_feature_extractor.pth'))
    chexnet_model.eval()
    
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(r'/checkpoint')

    # Load LSTM decoder
    feature_dim = 1024
    embedding_dim = 300
    hidden_dim = 512
    vocab_size = len(tokenizer)  # Ensure this is correct
    decoder = LSTMDecoder(feature_dim, embedding_dim, hidden_dim, vocab_size)
    decoder.load_state_dict(torch.load(r'/checkpoint/lstm_decoder.pth'))
    decoder.eval()
    return chexnet_model, decoder, tokenizer

chexnet_model, decoder, tokenizer = load_models()

# Define image transformation
def transform_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)  # Add batch dimension

# Function to generate report
def generate_report(image, chexnet_model, decoder, tokenizer):
    # Extract features
    image_features = chexnet_model(image)
    st.write("Extracted Features Shape:", image_features.shape)  # Log the features

    # Initialize LSTM with start token
    start_token = tokenizer.convert_tokens_to_ids(tokenizer.cls_token)
    input_ids = torch.tensor([[start_token]]).to(image.device)
    
    # Generate captions
    max_len = 150
    generated_ids = []
    for _ in range(max_len):
        outputs = decoder(image_features, input_ids)
        # Replace this line
        # next_token_id = torch.argmax(outputs[:, -1, :], dim=-1).item()

        # With sampling, e.g., using softmax to sample from the distribution:
        probabilities = torch.softmax(outputs[:, -1, :], dim=-1)
        next_token_id = torch.multinomial(probabilities, num_samples=1).item()
        generated_ids.append(next_token_id)
        
        # Stop if end token is generated
        if next_token_id == tokenizer.sep_token_id:
            break
        
        # Update input_ids
        input_ids = torch.cat([input_ids, torch.tensor([[next_token_id]]).to(image.device)], dim=1)

    # Decode the generated tokens to words
    generated_report = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_report

# Streamlit UI
st.title("Chest X-ray Report Generator")

# File uploader to upload chest X-ray image
uploaded_file = st.file_uploader("Choose a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load and display the image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Chest X-ray", use_column_width=True)

    # Preprocess image
    image_tensor = transform_image(image)

    # Generate report
    with st.spinner('Generating report...'):
        generated_report = generate_report(image_tensor, chexnet_model, decoder, tokenizer)

    # Display the generated report
    st.subheader("Generated Medical Report")
    st.write(generated_report)
