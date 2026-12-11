ROADVISION AI – PROFESSIONAL MULTI-PAGE STARTER

SETUP (Windows)
1. Extract this ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal and run: python -m venv venv
4. Activate: venv\Scripts\activate
5. Install: pip install -r requirements.txt
6. Run: python app.py
7. Open http://127.0.0.1:5000

INCLUDED
- Existing Flask + YOLOv8 camera/image/video detection backend.
- Your best_pothole.pt trained model.
- Your existing history.db with its 3 records preserved.
- data.yaml configuration.
- Multi-page navigation shell and existing live detection page.
- uploads/outputs folders (created empty; app also creates them).

IMPORTANT HONEST STATUS
This is a first multi-page packaging pass, not the fully completed 10-feature product shown in the design preview. Login/registration, admin roles, maintenance CRUD, map GPS markers, PDF/CSV report export and advanced analytics are not implemented yet. Several navigation pages are clearly marked as previews. Image/video detection remains in the original detection workspace at /live.

DATASET
Your data.yaml expects data/train/images and data/val/images. Dataset images/labels were not supplied, so training/retraining is not included. The supplied trained model is included.

The original SQLite history database is copied as-is; app startup will create the existing detection_history table if missing.
