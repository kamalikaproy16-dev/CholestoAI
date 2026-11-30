# CholestoAI — Streamlit deployment

Research prototype for three-class otoscopic image classification:
1. Central Perforation
2. Cholesteatoma
3. Normal Tympanic Membrane

## Files
- `streamlit_app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `model_config.json` — class order, input size and preprocessing
- `model/model.keras` — add your trained Keras model here

## Add the trained model
Place your actual trained model at exactly `model/model.keras`.
The model must be the trained three-class model whose output order matches `model_config.json`.

## Verify configuration
The configuration currently uses `zero_to_255`, input size `[224, 224]`, and the three classes above. Confirm these against the training notebook, especially the class-to-index mapping. Do not guess.

Supported preprocessing values: `zero_to_255`, `zero_to_one`, `mobilenet_v2`.

## Run locally
Use Python 3.10 or 3.11:
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud
1. Push the package files to a GitHub repository.
2. Upload the trained model as `model/model.keras`.
3. Go to https://share.streamlit.io/ and sign in.
4. Choose **Create app**.
5. Select your GitHub repository and branch.
6. Set **Main file path** to `streamlit_app.py`.
7. Deploy and wait for installation.
8. Test with separate held-out images from all three classes.

If GitHub rejects the model because of its size, use Git LFS or another supported model-storage option. Do not silently omit the model.

## Research-use limitation
This is an experimental research prototype, not a clinically validated medical device. Model scores are not clinically calibrated probabilities. Grad-CAM is an explanation aid, not lesion segmentation or proof of disease. Do not use results for diagnosis or treatment decisions. Upload patient images only with appropriate consent and authorization.
