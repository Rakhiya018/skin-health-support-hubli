# System design diagrams

## High-level architecture

```mermaid
flowchart LR
  P[Patient / Browser] --> UI[Streamlit UI]
  A[Administrator / Browser] --> UI
  UI --> AUTH[Authentication and role checks]
  UI --> ML[TensorFlow / Keras inference]
  UI --> DB[(SQLite local database)]
  AUTH --> DB
  ML --> DB
  UI --> DIR[Doctor directory]
  DIR --> DB
  UI --> APPT[Appointment request workflow]
  APPT --> DB
  A --> ADMIN[Protected admin console]
  ADMIN --> DB
```

## Patient screening and appointment data flow

```mermaid
flowchart TD
  S([Start]) --> L{Patient logged in?}
  L -- No --> R[Register or log in]
  R --> L
  L -- Yes --> H[Patient dashboard]
  H --> U[Upload skin image]
  U --> V[Validate and decode image]
  V --> M[Resize and normalize]
  M --> C[CNN model inference]
  C --> O[Show category and uncalibrated score]
  O --> D[Educational information and clinician advice]
  H --> Q[Choose directory listing and preferred slot]
  Q --> DB[(Save appointment as Pending)]
  DB --> AD[Administrator reviews request]
  AD --> X{Decision}
  X -- Confirm --> CF[Save confirmed date/time and note]
  X -- Reject --> RJ[Save rejected status and note]
  CF --> PD[Patient sees confirmed status]
  RJ --> PD2[Patient sees rejected status]
```

## Use-case diagram

```mermaid
flowchart LR
  Patient([Patient])
  Admin([Administrator])
  UC1((Create account / log in))
  UC2((Upload image and view screening))
  UC3((Browse dermatologist directory))
  UC4((Request appointment))
  UC5((Track appointment status))
  UC6((Review appointment requests))
  UC7((Confirm or reject request))
  UC8((Manage doctor listings))
  UC9((View patient records))
  Patient --- UC1
  Patient --- UC2
  Patient --- UC3
  Patient --- UC4
  Patient --- UC5
  Admin --- UC6
  Admin --- UC7
  Admin --- UC8
  Admin --- UC9
```

## Entity relationship diagram

```mermaid
erDiagram
  USERS ||--o{ APPOINTMENTS : submits
  USERS ||--o{ PREDICTIONS : receives
  DOCTORS ||--o{ APPOINTMENTS : selected_for
  USERS {
    int id PK
    string name
    string email UK
    string phone
    string salt
    string password_hash
    string role
    datetime created_at
  }
  DOCTORS {
    int id PK
    string doctor
    string clinic
    string specialization
    string address
    string phone
    string source
    boolean active
  }
  APPOINTMENTS {
    int id PK
    int user_id FK
    int doctor_id FK
    date preferred_date
    string preferred_time
    string notes
    string status
    date confirmed_date
    string confirmed_time
    string admin_note
    datetime created_at
  }
  PREDICTIONS {
    int id PK
    int user_id FK
    string predicted_class
    float confidence
    datetime created_at
  }
```

## Model pipeline

1. Read RGB image from a supported image file.
2. Apply orientation correction and resize to the model's input dimensions.
3. Convert pixels to floating-point values in the `[0, 1]` range.
4. The newly trained MobileNetV2 model applies its preprocessing layer internally.
5. The classifier returns class scores; the largest score is displayed as an uncalibrated model score.
6. The score is not a diagnostic probability and does not represent clinical certainty.
