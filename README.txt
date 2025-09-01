Project Overview
This project implements a Siamese Neural Network for image similarity detection. The model is based on ResNet-50 and is trained to extract meaningful embeddings from image pairs and compare their similarity.

File Descriptions
MSDS24036_02_Task01.py: The main script for training the Siamese Neural Network.

test_eval.py: A script to evaluate the trained model on two input images. It computes the similarity score between them.

best_model.pth: The trained model weights required for evaluation.

Requirements
Ensure you have the following dependencies installed before running the scripts:

Python 3.x
PyTorch
torchvision
Pillow

Running the Model
Training the Model
To train the model, execute the MSDS24036_02_Task01.py script:
python MSDS24036_02_Task01.py
This will train the Siamese Network and save the best model as best_model.pth.

Evaluating the Model
To test the model on two images, update the file paths in test_eval.py and run:
python test_eval.py
The script will load the trained model, process the two images, and print a similarity score. A lower score indicates higher similarity.

Notes
Ensure that best_model.pth is present in the working directory before running test_eval.py.

The script uses GPU if available; otherwise, it defaults to CPU.