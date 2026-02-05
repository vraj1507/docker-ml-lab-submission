# 🐳 Docker ML Lab - Iris Classification

**Author:** Vraj Patel  
**Date:** February 3, 2026  
**Purpose:** MLOps Lab Assignment Submission

## 📋 Overview

This project demonstrates containerizing a machine learning model training pipeline using Docker. The application trains a Random Forest classifier on the famous Iris dataset and runs entirely within a Docker container.

## 🎯 What This Lab Does

1. Loads the Iris dataset (150 samples, 3 species of flowers)
2. Splits data into training (80%) and testing (20%) sets
3. Trains a Random Forest classifier with 150 decision trees
4. Evaluates model accuracy on test data
5. Saves the trained model as a pickle file
6. Displays detailed training progress and results

## 🛠️ Technologies Used

- **Python 3.10**
- **Docker** for containerization
- **scikit-learn** for machine learning
- **joblib** for model serialization

## 📂 Project Structure

docker-ml-lab-submission/
├── Dockerfile # Docker container configuration
├── README.md # This file
├── .dockerignore # Files to exclude from Docker build
└── src/
├── main.py # Main training script
└── requirements.txt # Python dependencies


## 🚀 How to Run This Lab

### Prerequisites
- Docker installed on your system ([Download here](https://www.docker.com/products/docker-desktop))

### Step 1: Build the Docker Image

```bash
docker build -t vraj-iris-ml:v1 .
