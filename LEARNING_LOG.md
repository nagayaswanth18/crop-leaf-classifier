# Learning Log — `crop-leaf-classifier`

Project goal: Build an end-to-end potato leaf disease classifier in PyTorch (MobileNetV2 transfer learning on CPU) with modular `src/` files, feature-branch Pull Requests, and a Streamlit web app.

---

### Date: 2026-12-25 | Session Goal: Set up repo, CPU PyTorch environment, PR #1, and dataset split
- **Repo & Environment:**
  - Created public GitHub repo `crop-leaf-classifier` (with `README.md` and Python `.gitignore`) and cloned it to `~/projects/crop-leaf-classifier`.
  - Created isolated `venv` (Python `3.14.4`) and installed CPU-only PyTorch wheels using `--index-url https://download.pytorch.org/whl/cpu` to avoid downloading large unused NVIDIA CUDA packages (laptop has Intel UHD Graphics 620, so `CUDA available: False`).
  - Installed `pillow` and `streamlit`, saved `requirements.txt`, and verified `PyTorch: 2.16.0+cpu | Torchvision: 0.29.2+cpu`.
  - Created folder skeleton (`data/train`, `data/val`, `models`, `src`) and starter files (`src/__init__.py`, `src/dataset.py`, `src/model.py`, `src/train.py`, `app.py`, `LEARNING_LOG.md`), pushed to `main` (`da8aa65`).
- **Git & GitHub Concepts Learned:**
  - Practiced feature branches and Pull Requests after finishing the freeCodeCamp Git & GitHub crash course instead of committing straight to `main`.
  - **PR #1 (`chore/update-gitignore` → `main`):** Added `data/` and `models/*.pth` to `.gitignore`, verified with `git check-ignore -v`, merged on GitHub (`78ee989`, 4 commits on `main`), and synced locally with `git pull origin main`.
- **Dataset & Split (`src/split_data.py` on branch `feat/dataset-pipeline`):**
  - Downloaded 3-class Potato Disease Dataset from Kaggle (`faysalmiah1721758/potato-dataset`, 2,152 RGB images) into `data/raw/`.
  - Wrote reproducible 80/20 per-class split (`SEED = 42`, `pathlib.Path`, case-insensitive `.jpg`/`.jpeg`/`.png` filter via `.lower()`, `shutil.copy2` so `data/raw/` stays intact).
  - Split results (`python3 -m src.split_data`):
    - `Potato___Early_blight`: 800 train | 200 val (1,000 total)
    - `Potato___Late_blight`: 800 train | 200 val (1,000 total)
    - `Potato___healthy`: 121 train | 31 val (152 total)
    - Overall: 1,721 train | 431 val — noticed strong class imbalance (`800` vs. `121` healthy training images), so per-class recall/F1 must be tracked alongside accuracy.
- **Errors I Hit & How I Fixed Them:**
  - *Error:* Accidentally selected all 224 lines of `.gitignore` in VS Code before editing.
    *Fix:* Cleared the selection without overwriting and appended the new rules safely from the terminal with `printf ... >> .gitignore`.
  - *Error:* `Ctrl + C` / `Ctrl + V` did not work as expected inside VS Code's Linux terminal or Explorer sidebar when moving dataset folders.
    *Fix:* Used `Ctrl + Shift + C` / `Ctrl + Shift + V` in the Ubuntu VS Code terminal, and moved the extracted `Potato___*` folders into `data/raw/` using Ubuntu's Files app.
- **Next Step:** Set up PyTorch image transforms and `DataLoader` in `src/dataset.py`.

---

### Date: 2026-12-26 | Session Goal: Verify PyTorch practice environment & build `src/dataset.py` transforms
- **Separate Practice Workspace (`~/python/.venv`):**
  - Confirmed `~/python/.venv` works on CPU for short PyTorch tutorial drills (`torch 2.16.0+cu132`, `torchvision 0.29.2+cu132`, `torchaudio 2.11.1+cu132`, `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`, `scikit-learn 1.10.0`, `scipy 1.18.1`).
  - Kept `~/python/.venv` strictly separate from `~/projects/crop-leaf-classifier/venv` (`+cpu` wheels) so unused CUDA packages never enter `crop-leaf-classifier/requirements.txt`.
- **Errors I Hit & How I Fixed Them:**
  - *Error:* VS Code showed 2 yellow Pylance import warnings on `import torch` and `import torchvision` even though the script ran cleanly.
    *Fix:* Selected the exact `.venv` interpreter path, restarted the Python Language Server / reloaded VS Code, and closed stale terminal tabs. Warnings cleared (`0 errors, 0 warnings`).
- **Concepts Learned (PyTorch Mapped to Scikit-Learn):**
  - Mapped vision preprocessing to Sprint 1 tabular pipelines: `transforms.v2.Compose` ≈ `Pipeline`, `Normalize` ≈ `StandardScaler`, `ImageFolder` ≈ folder-based label mapping (`0`, `1`, `2` in ASCII order).
  - Used TorchVision `v2` API (`v2.ToImage()` + `v2.ToDtype(torch.float32, scale=True)`) instead of deprecated `ToTensor()`, with `Resize((224, 224))`, `RandomHorizontalFlip(p=0.5)` on training only, and ImageNet mean/std normalization (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).
- **Verification:**
  - Tested `get_transforms()` on `dd9c3ad3-aa94-4d00-88c8-8e4618e8832e___RS_Early.B 7633.JPG`: `shape: torch.Size([3, 224, 224]) | dtype: torch.float32 | min/max: -2.1 2.52`.
- **Next Step:** Add `ImageFolder` and `DataLoader` to `src/dataset.py`, merge PR #2, and build `src/model.py`.

---

### Date: 2026-12-27 | Session Goal: Finish data pipeline, MobileNetV2 model, and 5-epoch CPU training
- **Data Pipeline Completed (`src/dataset.py` — PR #2 merged):**
  - Added `get_dataloaders()` using `ImageFolder` and `DataLoader(batch_size=32, num_workers=0)` with `shuffle=True` for training and `shuffle=False` for validation.
  - Verified (`python3 -m src.dataset`): `Classes: ['Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy']`, `Train batches: 54 | Val batches: 14`, batch shape `torch.Size([32, 3, 224, 224])` (`torch.float32`).
  - Merged `feat/dataset-pipeline` into `main` via **PR #2**.
- **Transfer Learning Model (`src/model.py` — PR #3 merged):**
  - Built `build_model(num_classes=3)` loading pretrained `mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)` (`mobilenet_v2-7ebf99e0.pth`), froze all `model.features` layers (`requires_grad = False`), and replaced `model.classifier[1]` with `nn.Linear(in_features=1280, out_features=3)`.
  - Verified (`python3 -m src.model`): `Output shape: torch.Size([32, 3])`, `Total params: 2,227,715 | Trainable params: 3,843` (lightweight enough for laptop CPU training).
  - Merged `feat/model-architecture` into `main` via **PR #3**.
- **Training & Evaluation (`src/train.py` on branch `feat/training-loop`):**
  - Wrote `train_one_epoch()` with `model.train()` + `model.features.eval()` (keeps frozen BatchNorm stats steady), `nn.CrossEntropyLoss()`, `Adam(lr=1e-3)` on `model.classifier[1].parameters()`, and the 5-step update loop (`zero_grad` → forward → loss → `backward` → `step`).
  - 2-batch dry run: `Loss: 1.0667 | Acc: 45.31%` (expected starting loss near `ln(3) ≈ 1.10`).
  - Added `@torch.no_grad()` `evaluate()`, a plain-PyTorch confusion matrix and per-class report (no extra `scikit-learn` install needed in this `venv`), `torch.manual_seed(42)`, and best-epoch saving to `models/leaf_model.pth` (`8.8M`) and `models/class_names.json` (`77` bytes).
- **5-Epoch CPU Training Results (~418.6s / ~7 min total):**
  - Epoch 1/5 (84.6s): Train Loss `0.5396`, Acc `86.00%` | Val Loss `0.3157`, Acc `90.95%` *(saved)*
  - Epoch 2/5 (81.8s): Train Loss `0.2588`, Acc `92.27%` | Val Loss `0.2055`, Acc `96.29%` *(saved)*
  - Epoch 3/5 (83.7s): Train Loss `0.1830`, Acc `95.29%` | Val Loss `0.1562`, Acc `96.75%` *(saved)*
  - Epoch 4/5 (85.8s): Train Loss `0.1493`, Acc `96.40%` | Val Loss `0.1318`, Acc `96.98%` *(saved)*
  - Epoch 5/5 (82.7s): Train Loss `0.1308`, Acc `97.33%` | Val Loss `0.1151`, Acc `96.98%`
  - **Best Epoch Report (Epoch 4):**
    - `Potato___Early_blight`: Prec `0.980`, Rec `0.990`, F1 `0.985` (Support `200`)
    - `Potato___Late_blight`: Prec `0.961`, Rec `0.975`, F1 `0.968` (Support `200`)
    - `Potato___healthy`: Prec `0.962`, Rec `0.806`, F1 `0.877` (Support `31`)
  - **Confusion Matrix (rows=actual, cols=predicted):** `[[198, 2, 0], [4, 195, 1], [0, 6, 25]]`
- **Key Takeaways & Next Steps:**
  - `Potato___healthy` recall (`0.806`) lags behind both blight classes because 6 healthy leaves were predicted as Late blight—likely driven by the `121` vs. `800` class imbalance.
  - Because `if val_acc > best_val_acc:` uses strict `>`, Epoch 4 (`0.1318` val loss) was saved instead of Epoch 5 (`0.1151` val loss) on the `96.98%` accuracy tie.
  - PlantVillage photos have clean, uniform backgrounds, so outdoor field photos taken on phones will generally score lower than `96.98%`.
  - Next: Merge PR #4, build `app.py` with Streamlit (`st.file_uploader()` + `torch.softmax()`), and optionally test a v2 class-weighted loss experiment to raise `Potato___healthy` recall.

  ### Date: 2026-12-27 | Session Goal: Complete Streamlit app, PR #5, and cloud deployment
- **What Was Completed:**
  - Added `torch.softmax()` probabilities, class progress bars, and a `< 70%` borderline-confidence banner in `app.py`.
  - Validated on 3 `data/val/` images: Early Blight (`99.6%`), Late Blight (`98.6%`), and Healthy (`62.3%` Healthy vs. `34.1%` Late Blight — confirming the `121` vs. `800` class-imbalance pull).
  - Tested on an outdoor multi-leaf photo: low confidence (`41.9%` Early Blight, `33.1%` Healthy, `24.9%` Late Blight), showing domain shift away from PlantVillage's plain backgrounds.
  - Trimmed `requirements.txt` to 5 cloud-safe lines using `--extra-index-url https://download.pytorch.org/whl/cpu` and unlocked `!models/leaf_model.pth` (`8.8M`) in `.gitignore`.
  - Merged `feat/streamlit-app` into `main` via **PR #5**, deployed to Streamlit Community Cloud (`<paste-your-live-streamlit-url>`), and pinned the live link, description, and topics under GitHub **About**.