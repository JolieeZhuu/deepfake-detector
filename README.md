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
2. Go to Kaggle and create an API token for yourself. This allows you to download the dataset from Kaggle. Save it in your home directory (the default one it suggests).

3. Run the command in the root folder of this project. We will be downloading the one with 10K images:
```bash
sh data/download.sh rvf10k
```