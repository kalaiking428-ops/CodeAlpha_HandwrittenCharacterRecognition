# CodeAlpha — InkVision AI: Handwritten Character Recognition (v2.0 Web Platform)

Machine Learning Internship **Task 3: Handwritten Character Recognition** for **CodeAlpha**, upgraded into a **full-stack FastAPI + PyTorch web platform** with **User Login**, **Admin Command Center**, **SQLite persistence**, and a **SE-ResNet2D** vision backbone.

## What's New in v2.0

- **Advanced Vision Model (`resnet_se` in `src/model.py`)**: 2D Residual Convolutional Network with Squeeze-and-Excitation channel attention (`ResidualSEBlock2D`) + Dual Avg/Max spatial pooling (`HandwrittenResNetSE`), alongside `HandwrittenCharCNN` and CTC-ready `HandwrittenCRNN`.
- **Role-Based Authentication (`web/auth.py`, `web/db.py`)**:
  - **User Login & Registration** (`/login`): PBKDF2-HMAC-SHA256 salted password hashing + signed HTTP-only session cookies (`itsdangerous`).
  - **User Handwriting Studio (`/dashboard`)**: Interactive HTML5 Drawing Canvas (brush size, undo stack, clear), Test Samples, Drag-and-Drop Image Upload, Single Character (`28×28` preview + Top-5 probabilities) & Multi-Character Word Segmentation (bounding-box overlay), and personal history.
  - **Admin Command Center (`/admin`)**: Global KPI cards, all-user OCR logs with search & CSV export (`/api/admin/export-csv`), user/role management (create, enable/disable, promote/demote, delete), model training curves & `47×47` confusion matrix, and security audit trail.

### Default Demo Accounts (Pre-Seeded on First Launch)
| Role | Username | Password | Portal |
|---|---|---|---|
| **User** | `user` | `User@123` | `/dashboard` |
| **Admin** | `admin` | `Admin@123` | `/admin` |

## Benchmark Results (EMNIST Balanced — 61,346 Characters, 47 Classes)

- **Active Model (`resnet_se`)**: Best Validation Accuracy **`89.13%`**, Test Accuracy **`89.05%`**, Macro F1 **`88.91%`** across `9,202` held-out test characters (`0–9`, `A–Z`, `11` lowercase).

## Quick Start in VS Code

1. Open `CodeAlpha_HandwrittenCharacterRecognition` in **VS Code**.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Full-Stack Website (FastAPI on port 8001):**
   ```bash
   python webapp.py
   ```
   Open **http://127.0.0.1:8001** in your browser.
4. *(Alternative)* Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
5. Run unit & integration tests:
   ```bash
   python -m pytest -v
   ```
