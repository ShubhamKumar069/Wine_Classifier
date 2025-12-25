Wine_Classifier

Description:
Wine Classification using PyTorch. A neural network predicts the wine type (Class 1, 2, or 3) from 13 chemical and physical properties. Includes data preprocessing, model training, and evaluation for supervised learning.

Model

Input layer: 13 features

Hidden layers: 16 → 8 → 3

Activation: ReLU

Output: CrossEntropyLoss

How to Run


pip install torch pandas scikit-learn
python wine_nn.py
