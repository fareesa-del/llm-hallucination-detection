# llm-hallucination-detection
An NLP-based machine learning system for detecting potential hallucinations in LLM-generated responses using text classification and linguistic feature extraction. Exploring claim verification, RAG, and web search integration to improve factual reliability.
# LLM Hallucination Detection

## Overview
This project explores the detection of hallucinations in Large Language Model (LLM) responses using machine learning and Natural Language Processing (NLP). It uses the HaluEval dataset to classify responses as hallucinated or non-hallucinated.

## Objectives
- Develop a machine learning-based approach to identify potentially hallucinated responses.
- Compare model performance using different text representations.
- Evaluate the effectiveness of Logistic Regression and Support Vector Machine (SVM) classifiers.

## Dataset
The project uses the **HaluEval QA Samples** dataset, containing 10,000 samples with knowledge, questions, answers, and hallucination labels.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Hugging Face Datasets
- TF-IDF Vectorization
- Matplotlib

## Methodology
1. **Data Preparation:** Loaded and explored the HaluEval dataset.
2. **Preprocessing:** Converted text to lowercase and removed extra whitespace.
3. **Feature Extraction:** Applied TF-IDF vectorization using unigrams and bigrams.
4. **Model Training:** Implemented Logistic Regression and Linear SVM classifiers.
5. **Hyperparameter Tuning:** Used GridSearchCV to identify suitable model parameters.
6. **Evaluation:** Compared models using accuracy, precision, recall, F1-score, and confusion matrix.

## Results

The best-performing experiment used a Linear SVM classifier trained on answer text only.

| Metric | Result |
|---|---:|
| Accuracy | 92.65% |
| Precision | 92.81% |
| Recall | 92.65% |
| Macro F1-score | 92.64% |
| Weighted F1-score | 92.64% |

These results are from the current experimental setup and do not represent a complete fact-verification system.

## How to Run
1. Clone or download this repository.
2. Open `LLM_hallucination_detector.ipynb` in Google Colab or Jupyter Notebook.
3. Install the required dependencies if they are not already installed.
4. Run the notebook cells in sequence.

## Future Work
- Explore linguistic and semantic features for improved detection.
- Integrate claim detection and fact verification.
- Experiment with Retrieval-Augmented Generation (RAG).
- Explore web search and locally hosted LLMs using Ollama.

## Project Status
This project is currently under development. The existing notebook focuses on machine learning-based hallucination classification, while fact verification and RAG integration are planned extensions.
