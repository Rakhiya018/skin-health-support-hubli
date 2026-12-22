# Skin Health Support – AI-Based Skin Disease Screening

A Streamlit final-year CSE project combining an experimental TensorFlow/Keras image classifier, patient accounts, a Hubli dermatologist directory, appointment requests, and a separate administrator console.

> **Medical limitation:** This is an educational screening project, not a diagnosis, medical device, or clinically validated service. Model scores are uncalibrated outputs, not probabilities of disease. Do not use results to delay care or choose treatment.

## 1. Current project contents

- `app.py` — Streamlit application, authentication, patient portal, screening inference, directory, appointment workflow, and admin console.
- `train_model.py` — MobileNetV2 transfer-learning training and independent test evaluation.
- `skin_disease_model.h5` — supplied eight-class model.
- `doctors_hubli.json` — public-source clinic listings supplied with the starter project; verify each listing before relying on it.
- `skin-disease-datasaet/train_set/` and `test_set/` — supplied disease image folders.
- `training_data/train/Healthy_Skin/` — intentionally empty. Healthy-skin classification is not trained.
- `assets/` — supplied project screenshots.

The app uses the eight-class model until a newly trained `skin_disease_model_9class.keras` and matching `class_names.json` exist. It never fabricates a Healthy Skin output.

## 2. Windows setup (PowerShell / VS Code)

Python 3.12 (64-bit) is recommended. TensorFlow 2.18 supports Python 3.12.

```powershell
cd path\to\skin-disease-detection-cnn-main
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## 3. Patient and administrator access

- Patients create accounts from the landing page. Email is unique; passwords are PBKDF2-HMAC-SHA256 hashed with a random salt.
- Patient sessions are held in Streamlit session state. This is suitable for a classroom demonstration, not a hardened identity platform.
- Admin access is separate and not shown in patient navigation. Open `http://localhost:8501/?page=admin`.
- Configure credentials in `.streamlit/secrets.toml`:

```toml
[admin]
username = "replace-with-admin-username"
password = "use-a-long-unique-secret"
```

Create the `.streamlit` folder if it does not exist. Do not commit `secrets.toml`. Environment alternatives are `SKINHEALTH_ADMIN_USERNAME` and `SKINHEALTH_ADMIN_PASSWORD`.

## 4. Database

Local development uses SQLite at `skin_health.db` (created automatically). Set `SKINHEALTH_DB` to a writable persistent path if required.

SQLite on Streamlit Community Cloud is not durable across all redeploy/restart scenarios. For production or real patient data, configure a managed PostgreSQL database, TLS, least-privilege credentials, backups, retention/deletion processes, monitoring and access controls. The current code is a local demonstration and does not claim production-grade health-data compliance.

## 5. CNN model and dataset

### Existing eight-class model

The supplied model has these eight output categories:

1. Cellulitis
2. Impetigo
3. Athlete's Foot
4. Nail Fungus
5. Ringworm
6. Cutaneous Larva Migrans
7. Chickenpox
8. Shingles

Inference resizes RGB images to the model's input dimensions and scales pixel values to `[0,1]`. The new training script embeds MobileNetV2 preprocessing inside the model, so its inference input is also `[0,1]`.

### Add Healthy Skin correctly

Do not rename another category or insert a label manually. Obtain diverse, legally usable, consented healthy-skin images with suitable clinical review. Add them to:

```text
training_data/
  train/
    Healthy_Skin/
      image001.jpg
  test/
    Healthy_Skin/
      independent001.jpg
```

The test images must be independent and must not be used during training or tuning. Ensure each image is correctly labelled and that near-duplicates or images from the same subject/session do not leak across splits. The existing disease test folders are treated as independent test data.

### Train and evaluate

```powershell
.\.venv\Scripts\Activate.ps1
python train_model.py
```

The script:
- validates readable image files;
- makes a stratified-by-class train/validation holdout from the supplied training folders;
- keeps `test_set` untouched for final evaluation;
- uses MobileNetV2 transfer learning and training-only augmentation;
- saves `skin_disease_model_9class.keras` (name retained for compatibility; it can contain eight classes if no Healthy Skin data is supplied);
- saves `class_names.json`, `evaluation_results.json`, `training_history.json`, `accuracy.png`, `loss.png`, and `confusion_matrix.png`.

**Important:** the supplied dataset has limited class counts and source provenance should be reviewed. The test set is only as independent and representative as its collection process. Report the actual generated metrics; do not claim accuracy before running evaluation. For a nine-class model, provide an independent healthy-skin test set as well as training images. Do not use the model clinically without rigorous external validation and qualified oversight.

## 6. Appointment workflow

Patient appointment requests are saved with a unique database ID and default `Pending` status. An administrator can review and set `Confirmed` or `Rejected`, including confirmed date/time and a message. Patients see the updated status on their dashboard.

A request submitted to this app is **not** a confirmed booking with the clinic. No email, SMS, WhatsApp or clinic-side integration is configured. No notification is claimed to have been sent.

## 7. Dermatologist directory

The initial records are loaded from `doctors_hubli.json` into SQLite on first run. They are the supplied public listings, not independently verified by this code. Confirm doctor name, credentials, clinic address, contact details and availability before demonstration or publication. Administrators can add, edit and deactivate records. Do not add unverified details or imply endorsement.

## 8. GitHub and Streamlit Community Cloud

1. Test locally first.
2. Create a GitHub repository. Keep it private while reviewing the dataset licensing and source terms.
3. Ensure `.gitignore` excludes secrets, database files, private data and local environments.
4. Commit the source, permitted dataset/model assets and documentation only when redistribution is allowed.
5. In Streamlit Community Cloud, deploy `app.py` from the repository.
6. In the app's Advanced settings / Secrets area, add the TOML credentials shown above.
7. For persistent data, configure a managed PostgreSQL service and update database access code before real deployment. Do not rely on a local SQLite file for durable hosted patient records.
8. TensorFlow and model size may exceed free deployment resource limits. Review deployment logs and hosting constraints.

## 9. Privacy and security limitations

The app asks for consent before account creation and avoids permanently storing uploaded images. It stores patient contact details and appointment notes in the configured database. The admin login uses a secret-held credential and role separation; this is a demonstration control, not a substitute for hardened production authentication, MFA, rate limiting, audit logs, secure cookie/session controls or formal security testing. Use synthetic patient records in demos. Do not upload identifiable photographs or real patient records to a public repository.

## 10. Suggested final-year report structure

1. Abstract and introduction
2. Problem statement, objectives and scope
3. Existing and proposed systems
4. Requirements and technology stack
5. System architecture and data-flow diagram
6. Use-case diagram and ER diagram
7. Database design
8. CNN / MobileNetV2 methodology and preprocessing
9. Dataset provenance, class distribution and split strategy
10. Training, validation and independent-test methodology
11. Actual evaluation results (accuracy, precision, recall, F1, confusion matrix)
12. Application modules and screenshots captured from the running build
13. Functional and security test cases
14. Limitations, ethical considerations and future enhancements
15. Conclusion and references

Do not invent screenshots, model metrics, clinical validation, doctor credentials or clinic bookings. Capture screenshots from your own successful local run and include the actual `evaluation_results.json` output after training.

## 11. Architecture diagrams

See [`docs/architecture.md`](docs/architecture.md) for the high-level architecture, data-flow, use-case, ER and model-pipeline diagrams.
