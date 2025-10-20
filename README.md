# Automated Diagnostic Report Generation from Chest X-ray Images
## Introduction
This project integrates Natural Language Processing (NLP) and Computer Vision (CV) to extract features from chest X-ray images and automatically generate descriptive diagnostic reports. Our main goal was to develop a deep learning model that generates concise and informative captions for chest X-ray images.

## Dataset
We used the **MIMIC-CXR v1** benchmark dataset from hugging face. It contains 89000 records with the three main columns `image, report, text`.

![DataExample](Images/DataExample.png)

## Encoding
For the first part of encoding and extracting features from the input image, we used mainly Chexnet, a DenseNet-121 based model pre-trained on the ChestX-ray14 dataset. 
It's well known of its outstanding performance in the medical field.

To ensure consistency with the trained data, we resized and normalized the input images before processing.

## Decoding
For the report generation from the extracted features, we tried to develop a simple LSTM model, a bidirectional LSTM model, or using Vision transformers and GPT-2. The best results were achieved by fine-tuning a simple LSTM decoder with dropout layers to avoid overfitting.

## Evaluation
We evaluated the generated reports using the **BLEU score**, a standard NLP metric that measures how closely the generated report matches the reference (ground truth) report.

## Deployment
We deployed our model using Streamlit, providing a simple web interface for users to easily generate diagnostic reports from chest X-ray images.

![interface](Images/interface.png)

## Our Team
This project was done by our team:
- Abdelrhman Waleed
- Doha Ragab
- Yousef Albasel