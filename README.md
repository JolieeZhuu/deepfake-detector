# Deepfake Detection on Human Faces

## Installation
1. Create a virtual environment (assuming you have Python 3.9+). You may need to downgrade to 3.12, otherwise some of the Python packages won't install properly.
```bash
python -m venv .env # or python3.12
source .env/bin/activate
pip install -r requirements.txt # or pip3.12
```
or
```bash
python -m venv .env # or python3.12
powershell -ExecutionPolicy Bypass -File ".env/Scripts.activate"
pip install -r requirements.txt # or pip3.12
```
2. Go to Kaggle and create an API token for yourself. This allows you to download the dataset from Kaggle. Save it in your home directory (the default one it suggests). If you do not want to generate an API token, then you can skip step 3 and download it off the browser.

3. Run the command in the root folder of this project. We will be downloading the one with 10K images:
```bash
sh data/download.sh rvf10k
```

4. Rename `rvf10k/valid` to `rvf10k/test`. We will treat their validation set as the test set. Place `rvf10k` into a folder called `data`.

## Build and Run
Before running any models, you must first have the feature extracted dataset (extracted using a frozen backbone pre-trained head, ResNet-18). You may run `feature_extraction.py`, which will generate a `features.npz` file for you. Alternatively, you may visit our [Google Drive folder](https://drive.google.com/drive/folders/1K29LEROLJtDjhvSe3A6M_h3RnLb2sEym?usp=sharing), where you can download the file directly. Please place it directly into `data`, parallel to `rvf10k`.

The easiest way to run and test each model is by simply opening up the Python notebook of one of our 5 models (KNN classifier, Random Forest, Logistic Regression, SVM, and CNN) and clicking, `Run All`. Note, however, that Random Forest and SVM (especially with RBF and Polynomial kernels) take over 20 minutes to run. If you would like to skip this process, you may visit our our [Google Drive folder](https://drive.google.com/drive/folders/1K29LEROLJtDjhvSe3A6M_h3RnLb2sEym?usp=sharing), where we have stored the results for RF, SVM RBF, and SVM polynomial.

## Authors
[@LucAsl14](https://github.com/LucAsl14), [@Aaron-Wang4932](https://github.com/Aaron-Wang4932), [@Lyegamer](https://github.com/Lyegamer), [@JolieeZhuu](https://github.com/JolieeZhuu)