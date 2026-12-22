#!/bin/bash

# --------------------------------------------------------
# Script to download the "handwriting-recognition" dataset
# from Kaggle, unzip it, and remove it. 
# --------------------------------------------------------

# Download Dataset
# ----------------
# -L : follow redirects (needed for Kaggle download links)
# -o : specify output file path and name

curl -L -o ./handwriting-data.zip https://www.kaggle.com/api/v1/datasets/download/landlord/handwriting-recognition

# Unzip Dataset
# -------------
unzip -o ./handwriting-data.zip -d ../experiments/data/raw/landlord/

# Remove the Zip File
# -------------------
rm ./handwriting-data.zip


# Organize Folders and Files
# --------------------------
mkdir ../experiments/data/raw/landlord/test/images
mkdir ../experiments/data/raw/landlord/train/images
mkdir ../experiments/data/raw/landlord/validation/images

mv ../experiments/data/raw/landlord/test_v2/test ../experiments/data/raw/landlord/test/images/
mv ../experiments/data/raw/landlord/train_v2/train ../experiments/data/raw/landlord/train/images/
mv ../experiments/data/raw/landlord/validation_v2/validation ../experiments/data/raw/landlord/validation/images

rm -rf ../experiments/data/raw/landlord/test_v2
rm -rf ../experiments/data/raw/landlord/train_v2
rm -rf ../experiments/data/raw/landlord/validation_v2

mv ../experiments/data/raw/landlord/written_name_test_v2.csv ../experiments/data/raw/landlord/test/label.csv
mv ../experiments/data/raw/landlord/written_name_train_v2.csv ../experiments/data/raw/landlord/train/label.csv
mv ../experiments/data/raw/landlord/written_name_validation_v2.csv ../experiments/data/raw/landlord/validation/label.csv

# ----------------------------------------------------------------------
# Note:
# 1. This will only work if you have Kaggle API credentials set up.
#    Place your kaggle.json file in ~/.kaggle/kaggle.json
#    and set permissions: chmod 600 ~/.kaggle/kaggle.json
# 2. If you face authentication errors, consider using the
#    Kaggle CLI instead: 
#       kaggle datasets download landlord/handwriting-recognition -p ../
# ----------------------------------------------------------------------
