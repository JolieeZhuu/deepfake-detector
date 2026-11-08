# Deepfake Detection on Human Faces

## Installation
1. Create a virtual environment (assuming you have Python 3.9+)
```bash
python -m venv env
source env/bin/activate
pip install -r requirements.txt
```
2. Add a `.secrets` folder
```bash
mkdir .secrets
```

3. Go to Kaggle and create an API token for yourself. This allows you to download the dataset from Kaggle. Save it in your home directory (the default one it suggests).

4. Run the command in the root folder of this project. We will be downloading the one with 10K images:
```bash
sh data/download.sh rvf10k
```