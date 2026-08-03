@echo off
echo Starting Depression Detection System Setup and Training...

:: 1. Generate Data
echo Generating synthetic data...
python src/preprocessing/generate_data.py

:: 2. EDA
echo Running EDA...
python src/preprocessing/eda_analysis.py

:: 3. Train ML Models
echo Training Machine Learning Models...
python src/training/train_ml.py

:: 4. Train DL Model
echo Training Deep Learning Model...
python src/training/train_dl.py

echo Setup Complete! Models are saved in 'models/'.
echo To run the application, execute: python src/app/main.py
pause
