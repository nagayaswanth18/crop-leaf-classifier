# crop-leaf-classifier

End-to-end potato leaf disease classifier built with PyTorch (transfer learning on MobileNetV2, trained on CPU) and deployed with Streamlit.

## Live Demo
- **App URL:** *(https://crop-leaf-classifier-n84vlwvyvqjs4dfqz8bfvg.streamlit.app/)*

## Project Structure
- `src/split_data.py` — Reproducible 80/20 per-class split (`SEED = 42`) from `data/raw/` into `data/train/` and `data/val/`
- `src/dataset.py` — TorchVision `v2` transforms (`224×224`, `RandomHorizontalFlip` on training only, ImageNet normalization), `ImageFolder`, and `DataLoader` (`batch_size=32`)
- `src/model.py` — Frozen pretrained `MobileNetV2` (`MobileNet_V2_Weights.DEFAULT`) with a 3-class linear classification head (`3,843` trainable / `2,227,715` total parameters)
- `src/train.py` — 5-epoch CPU training loop (`CrossEntropyLoss`, `Adam(lr=1e-3)`), validation confusion matrix & per-class report, best-epoch checkpoint saving
- `models/leaf_model.pth` & `models/class_names.json` — Saved `state_dict` weights (`8.8 MB`) and `ImageFolder` class label order
- `app.py` — Streamlit web app for uploading JPG/PNG leaf photos and viewing softmax probabilities

## Dataset
Potato subset from the Kaggle Potato Disease Dataset (`faysalmiah1721758/potato-dataset`, 2,152 RGB images):

| Class | Train | Val | Total |
| :--- | :---: | :---: | :---: |
| `Potato___Early_blight` | 800 | 200 | 1,000 |
| `Potato___Late_blight` | 800 | 200 | 1,000 |
| `Potato___healthy` | 121 | 31 | 152 |

## Validation Results (5 Epochs on CPU, ~7 min)
- **Best Saved Checkpoint (Epoch 4):** `96.98%` validation accuracy (`418/431`), `0.1318` validation loss *(Epoch 5 tied at `96.98%` with `0.1151` loss)*

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Potato___Early_blight` | 0.980 | 0.990 | 0.985 | 200 |
| `Potato___Late_blight` | 0.961 | 0.975 | 0.968 | 200 |
| `Potato___healthy` | 0.962 | 0.806 | 0.877 | 31 |

Confusion matrix (rows = actual, cols = predicted): `[[198, 2, 0], [4, 195, 1], [0, 6, 25]]`

## Known Limitations
- **Class imbalance:** With `121` healthy training images vs. `800` for each blight class, `Potato___healthy` recall (`0.806`) lags behind both disease classes (6 healthy validation leaves were predicted as Late blight, and one correctly classified healthy validation sample scored `62.3%` Healthy vs. `34.1%` Late blight).
- **Domain shift on field photos:** PlantVillage images show single leaves on plain backgrounds. Testing on an outdoor multi-leaf photo produced low confidence (`41.9%` Early Blight, `33.1%` Healthy, `24.9%` Late Blight).
- **Checkpoint tie-breaker:** Strict `val_acc > best_val_acc` saved Epoch 4 (`0.1318` val loss) instead of Epoch 5 (`0.1151` val loss).

## Run Locally
```bash
git clone [https://github.com/nagayaswanth18/crop-leaf-classifier.git](https://github.com/nagayaswanth18/crop-leaf-classifier.git)
cd crop-leaf-classifier
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py