#!/bin/bash

# 1. Download a specific dataset from Kaggle
# 2. Unzip the CSV

baseUrl='https://www.kaggle.com/api/v1/datasets/download/'
dataset='swarupsudulaganti/uk-house-price-prediction-dataset-2015-to-2024'

# extract a name from $dataset
datasetName=`basename $dataset`
printf "Dataset name: $datasetName\n"

# download + unzip
printf "${baseUrl}${dataset}\n"
curl -L -o $(pwd)/"${datasetName}.zip" "${baseUrl}${dataset}"

echo "finished."

