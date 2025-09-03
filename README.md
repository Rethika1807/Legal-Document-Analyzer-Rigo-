
y
# ClauseWise MVP

AI-powered legal document analyzer using IBM Granite 3.0 2B Instruct with a Streamlit UI.


 
## Features
- Clause simplification
- Named Entity Recognition (NER)
- Clause extraction
- Document type classification
- PDF, DOCX, TXT support

## Setup
1. Create a Python 3.10+ virtual environment.
2. Install dependencies:
```
pip install -r requirements.txt
```
3. (Optional, GPU) Install a CUDA-enabled PyTorch from the official selector if needed.

## Run
```
streamlit run app.py
```

## Notes
- Model: `ibm-granite/granite-3.0-2b-instruct`
- For large docs, the app truncates input to keep within context. Chunking can be enabled later.

