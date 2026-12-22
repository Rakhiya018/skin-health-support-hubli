from __future__ import annotations
import os, re, json, sqlite3, hashlib, hmac, secrets
from pathlib import Path
from datetime import date, datetime, time
import streamlit as st
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

BASE = Path(__file__).parent
DB_PATH = Path(os.getenv("SKINHEALTH_DB", str(BASE / "skin_health.db")))
DOCTOR_FILE = BASE / "doctors_hubli.json"
MODEL_CANDIDATES = [BASE / "skin_disease_model_9class.keras", BASE / "skin_disease_model.h5"]
EIGHT_CLASSES = ["Cellulitis", "Impetigo", "Athlete's Foot", "Nail Fungus",
                 "Ringworm", "Cutaneous Larva Migrans", "Chickenpox", "Shingles"]
CONDITIONS = {
 "Cellulitis": ("A bacterial infection involving deeper layers of skin. It needs prompt medical assessment.", "Seek prompt medical care, especially if redness spreads, pain increases or fever develops."),
 "Impetigo": ("A contagious superficial bacterial skin infection that can cause sores and crusting.", "Avoid sharing towels and arrange assessment with a qualified clinician."),
 "Athlete's Foot": ("A common fungal infection that often affects skin between the toes.", "Keep feet clean and dry and seek advice from a pharmacist or clinician."),
 "Nail Fungus": ("A fungal infection that may affect the appearance and texture of a nail.", "A clinician can confirm the cause because nail changes have several possible explanations."),
 "Ringworm": ("A fungal skin infection that can cause an expanding, ring-shaped rash.", "Avoid sharing personal items and consult a clinician for appropriate treatment."),
 "Cutaneous Larva Migrans": ("A skin condition associated with larvae migrating within the superficial skin.", "Arrange medical assessment; do not attempt to treat based on an image prediction."),
 "Chickenpox": ("A contagious viral illness that can cause an itchy blister-like rash.", "Contact a healthcare professional for guidance and avoid exposing others if infection is suspected."),
 "Shingles": ("A viral condition that can cause a painful rash, often on one side of the body.", "Seek prompt medical advice, particularly if the rash is near an eye or you have significant pain."),
 "Healthy Skin": ("The model's healthy-skin category is only available after training with suitable, reviewed examples.", "A model result cannot confirm that skin is healthy. Seek assessment for persistent or changing concerns.")
}
st.set_page_config(page_title="Skin Health Support", page_icon="🩺", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(135deg,#f5fbfb 0%,#f7faff 55%,#eef8f7 100%)}
.block-container{padding-top:1.7rem;max-width:1180px}
.hero{padding:2.3rem 2.5rem;border-radius:26px;background:linear-gradient(120deg,#073b4c,#087e8b 58%,#31a6a0);color:white;margin-bottom:1.4rem;box-shadow:0 14px 38px #0b536022}
.hero h1{font-family:Manrope,sans-serif;font-size:2.55rem;line-height:1.15;margin:.2rem 0 .8rem;color:white}
.hero p{font-size:1.08rem;color:#e2ffff;max-width:680px}
.eyebrow{letter-spacing:.14em;text-transform:uppercase;font-size:.72rem;font-weight:800;color:#b8f3eb}
.card{background:white;border:1px solid #e0eeee;border-radius:18px;padding:1.15rem 1.25rem;box-shadow:0 8px 24px #164e5a0a;height:100%}
.card h3{margin:.1rem 0 .4rem;color:#104c57}
.metric{font-size:1.8rem;font-weight:800;color:#087e8b}
.muted{color:#617b82;font-size:.9rem}
.pill{display:inline-block;background:#e6f6f4;color:#087e8b;padding:.25rem .65rem;border-radius:20px;font-size:.76rem;font-weight:700}
div.stButton>button,div.stFormSubmitButton>button{border-radius:11px;font-weight:700;border:0;background:#087e8b;color:white;padding:.55rem 1rem}
div.stButton>button:hover,div.stFormSubmitButton>button:hover{background:#075d68;color:white}
[data-testid="stSidebar"]{background:#f0f8f8}
</style>""", unsafe_allow_html=True)

def connect():
    c=sqlite3.connect(DB_PATH, timeout=20, check_same_thread=False)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("""CREATE TABLE IF NOT EXISTS users(
      id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
      phone TEXT NOT NULL, salt TEXT NOT NULL, password_hash TEXT NOT NULL,
      role TEXT NOT NULL DEFAULT 'patient', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    c.execute("""CREATE TABLE IF NOT EXISTS doctors(
      id INTEGER PRIMARY KEY, doctor TEXT NOT NULL, clinic TEXT NOT NULL, specialization TEXT DEFAULT 'Dermatology',
      address TEXT NOT NULL, phone TEXT NOT NULL, source TEXT DEFAULT '', active INTEGER NOT NULL DEFAULT 1)""")
    c.execute("""CREATE TABLE IF NOT EXISTS appointments(
      id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id),
      doctor_id INTEGER REFERENCES doctors(id), preferred_date TEXT NOT NULL, preferred_time TEXT NOT NULL,
      notes TEXT DEFAULT '', status TEXT NOT NULL DEFAULT 'Pending', confirmed_date TEXT,
      confirmed_time TEXT, admin_note TEXT DEFAULT '', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    c.execute("""CREATE TABLE IF NOT EXISTS predictions(
      id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER REFERENCES users(id),
      predicted_class TEXT NOT NULL, confidence REAL NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
    c.commit()
    # Seed directory once from the supplied JSON; administrator can subsequently edit it.
    if c.execute("SELECT COUNT(*) FROM doctors").fetchone()[0] == 0 and DOCTOR_FILE.exists():
        try:
            for d in json.loads(DOCTOR_FILE.read_text(encoding="utf-8")):
                c.execute("INSERT INTO doctors(doctor,clinic,address,phone,source) VALUES(?,?,?,?,?)",
                          (d.get("doctor",""),d.get("clinic",""),d.get("address",""),d.get("phone",""),d.get("source","")))
            c.commit()
        except (ValueError, sqlite3.Error):
            pass
    return c

def pw_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 310000).hex()

def valid_email(value):
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value.strip()))

def current_user():
    return st.session_state.get("user")

def logout():
    st.session_state.pop("user", None)
    st.session_state.pop("admin", None)
    st.rerun()

def register_ui():
    st.subheader("Create your patient account")
    with st.form("register_form"):
        name=st.text_input("Full name")
        email=st.text_input("Email address")
        phone=st.text_input("Phone number")
        p1=st.text_input("Password",type="password",help="Use at least 10 characters.")
        p2=st.text_input("Confirm password",type="password")
        consent=st.checkbox("I agree to the privacy notice and consent to storing my account and appointment details.")
        submitted=st.form_submit_button("Create account")
    if submitted:
        if not all([name.strip(),email.strip(),phone.strip(),p1,p2]): st.error("Please complete all required fields.")
        elif not valid_email(email): st.error("Enter a valid email address.")
        elif len(p1)<10: st.error("Password must contain at least 10 characters.")
        elif p1!=p2: st.error("Passwords do not match.")
        elif not consent: st.error("Consent is required to create an account.")
        else:
            salt=secrets.token_hex(16); c=connect()
            try:
                c.execute("INSERT INTO users(name,email,phone,salt,password_hash) VALUES(?,?,?,?,?)",
                          (name.strip(),email.strip().lower(),phone.strip(),salt,pw_hash(p1,salt)))
                c.commit(); st.success("Account created. You can now log in.")
            except sqlite3.IntegrityError: st.error("An account with this email already exists.")
            finally: c.close()

def login_ui():
    st.subheader("Patient login")
    with st.form("login_form"):
        email=st.text_input("Email address")
        password=st.text_input("Password",type="password")
        submitted=st.form_submit_button("Login")
    if submitted:
        c=connect(); row=c.execute("SELECT * FROM users WHERE email=? AND role='patient'",(email.strip().lower(),)).fetchone(); c.close()
        if row and hmac.compare_digest(pw_hash(password,row["salt"]),row["password_hash"]):
            st.session_state.user={"id":row["id"],"name":row["name"],"email":row["email"],"phone":row["phone"]}
            st.rerun()
        st.error("Invalid email or password.")

@st.cache_resource
def load_model(path, modified):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)

def get_model_and_labels():
    nine=BASE/"skin_disease_model_9class.keras"; labels=BASE/"class_names.json"
    if nine.exists() and labels.exists():
        loaded_labels=json.loads(labels.read_text(encoding="utf-8"))
        return nine, loaded_labels, ("Healthy Skin" in loaded_labels)
    eight=BASE/"skin_disease_model.h5"
    return (eight,EIGHT_CLASSES,False) if eight.exists() else (None,[],False)

def screening():
    st.markdown("## AI skin screening")
    st.info("Educational screening only. This tool cannot diagnose, rule out disease or recommend medication. Seek professional advice for skin concerns.")
    path,labels,nine=get_model_and_labels()
    if path is None:
        st.warning("No trained model file was found. Add the supplied model or train a model using train_model.py.")
        return
    if not nine: st.warning("The available model contains eight disease categories. Healthy Skin is not trained and will not be predicted. Nine-class support remains pending suitable reviewed images and retraining.")
    uploaded=st.file_uploader("Upload a clear skin image (JPG, JPEG or PNG)",type=["jpg","jpeg","png"],key="skin_image")
    if uploaded:
        try:
            image=ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            st.image(image,caption="Uploaded image",width=380)
            if st.button("Analyze image",type="primary"):
                with st.spinner("Analyzing image..."):
                    model=load_model(str(path),path.stat().st_mtime)
                    shape=model.input_shape
                    height,width=int(shape[1]),int(shape[2])
                    arr=np.asarray(image.resize((width,height)),dtype=np.float32)/255.0
                    pred=np.asarray(model.predict(arr[None,...],verbose=0))[0]
                    if len(pred)!=len(labels): raise ValueError("Model output count does not match class labels. Check model and class_names.json.")
                    idx=int(np.argmax(pred)); label=labels[idx]; score=float(pred[idx])
                    c=connect()
                    if current_user(): c.execute("INSERT INTO predictions(user_id,predicted_class,confidence) VALUES(?,?,?)",(current_user()["id"],label,score)); c.commit()
                    c.close()
                    st.session_state.last_prediction={"label":label,"score":score}
            if st.session_state.get("last_prediction"):
                r=st.session_state.last_prediction
                st.markdown(f'<div class="card"><span class="pill">MODEL OUTPUT · NOT A DIAGNOSIS</span><h2>{r["label"]}</h2><div class="metric">{r["score"]:.1%}</div><p class="muted">Uncalibrated model score; not a medical probability or certainty.</p></div>',unsafe_allow_html=True)
                desc,nextstep=CONDITIONS.get(r["label"],("Educational information is unavailable for this category.","Consult a qualified dermatologist."))
                st.markdown("### About this category"); st.write(desc)
                st.markdown("### Suggested next step"); st.write(nextstep)
                st.warning("Image classifiers can be wrong, including when the image is unclear or the condition is outside the training classes. Do not delay urgent care based on this result.")
                if st.button("Clear result / analyze another image"): st.session_state.pop("last_prediction",None); st.rerun()
        except (UnidentifiedImageError, OSError): st.error("The uploaded file could not be read as a valid image.")
        except Exception as exc: st.error(f"Prediction could not be completed: {exc}")

def directory():
    st.markdown("## Dermatologist directory · Hubli")
    st.caption("Entries are imported from the project's supplied public-source directory. Details and availability can change; verify directly before visiting. Listing is not an endorsement.")
    c=connect(); rows=c.execute("SELECT * FROM doctors WHERE active=1 ORDER BY clinic").fetchall(); c.close()
    if not rows: st.info("No active doctor listings are available.")
    for d in rows:
        with st.container(border=True):
            st.markdown(f"### {d['clinic']}")
            st.write(f"**Doctor:** {d['doctor']}")
            st.write(f"**Specialization:** {d['specialization']}")
            st.write(f"**Address:** {d['address']}")
            st.write(f"**Contact:** {d['phone']}")
            if d["source"]: st.markdown(f"[View public listing/source]({d['source']})")

def request_appointment():
    u=current_user()
    if not u: st.info("Please log in to request an appointment."); return
    st.markdown("## Request an appointment")
    c=connect(); doctors=c.execute("SELECT id,doctor,clinic FROM doctors WHERE active=1 ORDER BY clinic").fetchall(); c.close()
    if not doctors: st.warning("No active clinic listings are currently available."); return
    opts={f"{d['doctor']} — {d['clinic']}":d["id"] for d in doctors}
    with st.form("appointment_form"):
        st.text_input("Patient name",value=u["name"],disabled=True)
        st.text_input("Registered email",value=u["email"],disabled=True)
        st.text_input("Phone number",value=u["phone"],disabled=True)
        choice=st.selectbox("Select dermatologist / clinic",list(opts))
        d=st.date_input("Preferred appointment date",min_value=date.today())
        t=st.time_input("Preferred appointment time",value=time(10,0))
        notes=st.text_area("Reason for visit (optional)",max_chars=500,help="Avoid entering highly sensitive medical details.")
        ok=st.form_submit_button("Submit appointment request")
    if ok:
        c=connect()
        c.execute("INSERT INTO appointments(user_id,doctor_id,preferred_date,preferred_time,notes) VALUES(?,?,?,?,?)",
                  (u["id"],opts[choice],d.isoformat(),t.strftime("%H:%M"),notes.strip()))
        c.commit(); c.close()
        st.success("Your appointment request has been received successfully! Our team will review your request and contact you with the appointment details.")
        st.caption("This is a request received by this application, not a confirmed booking with the clinic.")

def my_appointments():
    u=current_user()
    if not u: st.info("Log in to view appointment requests."); return
    c=connect(); rows=c.execute("""SELECT a.*,d.doctor,d.clinic FROM appointments a LEFT JOIN doctors d ON d.id=a.doctor_id
                                  WHERE a.user_id=? ORDER BY a.created_at DESC""",(u["id"],)).fetchall(); c.close()
    st.markdown("## My appointments")
    if not rows: st.info("You have not submitted an appointment request yet.")
    for a in rows:
        with st.container(border=True):
            st.markdown(f"**Request #{a['id']} · {a['status']}**")
            st.write(f"**Doctor / clinic:** {a['doctor'] or 'Listing unavailable'} · {a['clinic'] or ''}")
            st.write(f"**Preferred:** {a['preferred_date']} at {a['preferred_time']}")
            if a["status"]=="Confirmed":
                st.success("Your appointment has been confirmed.")
                st.write(f"**Confirmed doctor:** {a['doctor']}")
                st.write(f"**Confirmed date:** {a['confirmed_date']}")
                st.write(f"**Confirmed time:** {a['confirmed_time']}")
                if a["admin_note"]: st.write(f"**Administrator message:** {a['admin_note']}")
                st.caption("Please verify the appointment directly with the clinic; this application does not create a clinic-side booking.")
            elif a["status"]=="Rejected":
                st.error("Your appointment request could not be confirmed. Please contact the clinic or submit another request.")
                if a["admin_note"]: st.write(f"**Administrator message:** {a['admin_note']}")
            else: st.info("Your request is pending administrator review.")

def patient_dashboard():
    u=current_user()
    st.markdown(f'<div class="hero"><div class="eyebrow">PATIENT PORTAL</div><h1>Welcome, {u["name"].split()[0]}.</h1><p>Your skin-health information and appointment requests, in one place.</p></div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a: st.markdown('<div class="card"><h3>AI screening</h3><p class="muted">Explore an educational image-screening result.</p></div>',unsafe_allow_html=True)
    with b: st.markdown('<div class="card"><h3>Dermatologists</h3><p class="muted">Review public clinic listings in Hubli.</p></div>',unsafe_allow_html=True)
    with c: st.markdown('<div class="card"><h3>Appointments</h3><p class="muted">Request and track appointment status.</p></div>',unsafe_allow_html=True)
    tabs=st.tabs(["Skin screening","Find a dermatologist","Request appointment","My appointments","Profile"])
    with tabs[0]: screening()
    with tabs[1]: directory()
    with tabs[2]: request_appointment()
    with tabs[3]: my_appointments()
    with tabs[4]:
        st.write(f"**Name:** {u['name']}"); st.write(f"**Email:** {u['email']}"); st.write(f"**Phone:** {u['phone']}")
        if st.button("Log out"): logout()

def admin_credentials():
    try:
        return st.secrets["admin"]["username"],st.secrets["admin"]["password"]
    except Exception:
        return os.getenv("SKINHEALTH_ADMIN_USERNAME"),os.getenv("SKINHEALTH_ADMIN_PASSWORD")

def admin_login():
    st.markdown("## Administrator access")
    creds=admin_credentials()
    if not all(creds):
        st.error("Administrator credentials are not configured. Set [admin] username and password in .streamlit/secrets.toml or environment variables.")
        return
    with st.form("admin_login"):
        username=st.text_input("Administrator username")
        password=st.text_input("Password",type="password")
        ok=st.form_submit_button("Sign in")
    if ok:
        if hmac.compare_digest(username,creds[0]) and hmac.compare_digest(password,creds[1]):
            st.session_state.admin=True; st.rerun()
        st.error("Invalid administrator credentials.")

def admin_dashboard():
    if not st.session_state.get("admin"):
        admin_login(); return
    st.markdown('<div class="hero"><div class="eyebrow">SECURE ADMIN CONSOLE</div><h1>Administration</h1><p>Review appointment requests and maintain the directory.</p></div>',unsafe_allow_html=True)
    c=connect()
    totals=c.execute("SELECT COUNT(*) n FROM appointments").fetchone()["n"]
    pending=c.execute("SELECT COUNT(*) n FROM appointments WHERE status='Pending'").fetchone()["n"]
    confirmed=c.execute("SELECT COUNT(*) n FROM appointments WHERE status='Confirmed'").fetchone()["n"]
    rejected=c.execute("SELECT COUNT(*) n FROM appointments WHERE status='Rejected'").fetchone()["n"]
    patients=c.execute("SELECT COUNT(*) n FROM users WHERE role='patient'").fetchone()["n"]
    cols=st.columns(5)
    for col,label,val in zip(cols,["Requests","Pending","Confirmed","Rejected","Patients"],[totals,pending,confirmed,rejected,patients]):
        with col: st.markdown(f'<div class="card"><div class="muted">{label}</div><div class="metric">{val}</div></div>',unsafe_allow_html=True)
    t1,t2,t3=st.tabs(["Appointment management","Patient management","Doctor management"])
    with t1:
        rows=c.execute("""SELECT a.*,u.name,u.email,u.phone,d.doctor,d.clinic FROM appointments a
                          JOIN users u ON u.id=a.user_id LEFT JOIN doctors d ON d.id=a.doctor_id ORDER BY a.created_at DESC""").fetchall()
        if rows:
            st.dataframe([{"ID":r["id"],"Patient":r["name"],"Email":r["email"],"Phone":r["phone"],"Doctor":r["doctor"],"Clinic":r["clinic"],"Preferred date":r["preferred_date"],"Preferred time":r["preferred_time"],"Status":r["status"],"Requested":r["created_at"]} for r in rows],use_container_width=True,hide_index=True)
            ids=[r["id"] for r in rows]; selected=st.selectbox("Open appointment request",ids,format_func=lambda x:f"Request #{x}")
            r=next(x for x in rows if x["id"]==selected)
            st.markdown(f"**Patient:** {r['name']} · {r['email']} · {r['phone']}")
            st.write(f"**Reason / notes:** {r['notes'] or 'Not provided'}")
            with st.form("review_appointment"):
                status=st.selectbox("Decision",["Pending","Confirmed","Rejected"],index=["Pending","Confirmed","Rejected"].index(r["status"]))
                confirm_date=st.date_input("Confirmed date",value=date.fromisoformat(r["confirmed_date"]) if r["confirmed_date"] else date.fromisoformat(r["preferred_date"]))
                confirm_time=st.time_input("Confirmed time",value=time.fromisoformat(r["confirmed_time"]) if r["confirmed_time"] else time.fromisoformat(r["preferred_time"]))
                note=st.text_area("Administrator message",value=r["admin_note"] or "")
                save=st.form_submit_button("Save appointment update")
            if save:
                if status=="Confirmed":
                    c.execute("UPDATE appointments SET status=?,confirmed_date=?,confirmed_time=?,admin_note=? WHERE id=?",
                              (status,confirm_date.isoformat(),confirm_time.strftime("%H:%M"),note.strip(),selected))
                else:
                    c.execute("UPDATE appointments SET status=?,confirmed_date=NULL,confirmed_time=NULL,admin_note=? WHERE id=?",(status,note.strip(),selected))
                c.commit(); st.success("Appointment status updated."); st.rerun()
        else: st.info("No appointment requests yet.")
    with t2:
        people=c.execute("SELECT id,name,email,phone,created_at FROM users WHERE role='patient' ORDER BY created_at DESC").fetchall()
        st.dataframe([dict(x) for x in people],use_container_width=True,hide_index=True)
        if people:
            pid=st.selectbox("View patient appointment history", [x["id"] for x in people],format_func=lambda x:next(y["name"] for y in people if y["id"]==x))
            hist=c.execute("SELECT id,preferred_date,preferred_time,status,created_at FROM appointments WHERE user_id=? ORDER BY created_at DESC",(pid,)).fetchall()
            st.dataframe([dict(x) for x in hist],use_container_width=True,hide_index=True)
    with t3:
        doctors=c.execute("SELECT * FROM doctors ORDER BY clinic").fetchall()
        with st.expander("Add a doctor"):
            with st.form("add_doctor"):
                dn=st.text_input("Doctor name"); clinic=st.text_input("Clinic / hospital"); spec=st.text_input("Specialization",value="Dermatology")
                address=st.text_input("Address"); phone=st.text_input("Contact number"); source=st.text_input("Public source URL")
                add=st.form_submit_button("Add doctor")
            if add:
                if not all([dn.strip(),clinic.strip(),address.strip(),phone.strip()]): st.error("Name, clinic, address and phone are required.")
                else:
                    c.execute("INSERT INTO doctors(doctor,clinic,specialization,address,phone,source) VALUES(?,?,?,?,?,?)",(dn.strip(),clinic.strip(),spec.strip(),address.strip(),phone.strip(),source.strip())); c.commit(); st.success("Doctor added."); st.rerun()
        if doctors:
            did=st.selectbox("Select doctor to edit", [x["id"] for x in doctors],format_func=lambda x:next(y["clinic"] for y in doctors if y["id"]==x))
            dr=next(x for x in doctors if x["id"]==did)
            with st.form("edit_doctor"):
                dn=st.text_input("Doctor name",dr["doctor"]); clinic=st.text_input("Clinic",dr["clinic"]); spec=st.text_input("Specialization",dr["specialization"])
                address=st.text_input("Address",dr["address"]); phone=st.text_input("Phone",dr["phone"]); source=st.text_input("Source URL",dr["source"])
                active=st.checkbox("Active listing",value=bool(dr["active"]))
                save=st.form_submit_button("Update doctor")
            if save:
                c.execute("UPDATE doctors SET doctor=?,clinic=?,specialization=?,address=?,phone=?,source=?,active=? WHERE id=?",(dn.strip(),clinic.strip(),spec.strip(),address.strip(),phone.strip(),source.strip(),int(active),did)); c.commit(); st.success("Doctor updated."); st.rerun()
            if st.button("Deactivate selected doctor"):
                c.execute("UPDATE doctors SET active=0 WHERE id=?",(did,)); c.commit(); st.success("Doctor deactivated."); st.rerun()
    c.close()
    if st.button("Administrator logout"): logout()

def landing():
    st.markdown('<div class="hero"><div class="eyebrow">SKIN HEALTH SUPPORT</div><h1>Understand Your Skin.<br>Take the Next Step with Confidence.</h1><p>AI-powered skin screening and dermatologist support for the community.</p></div>',unsafe_allow_html=True)
    a,b=st.columns([1.25,1])
    with a:
        st.markdown("### A clearer next step for skin health")
        st.write("Explore an experimental image-screening tool, review public dermatologist listings in Hubli, and submit appointment requests for administrator review.")
        if st.button("Get started",type="primary"): st.session_state.page="auth"; st.rerun()
    with b:
        st.markdown('<div class="card"><span class="pill">HOW IT WORKS</span><h3>01 · Upload</h3><p class="muted">Choose a clear skin image.</p><h3>02 · Screen</h3><p class="muted">View the model category and uncalibrated score.</p><h3>03 · Explore</h3><p class="muted">Review public dermatologist listings.</p><h3>04 · Request</h3><p class="muted">Submit a preferred appointment time.</p><h3>05 · Track</h3><p class="muted">See pending, confirmed or rejected status.</p></div>',unsafe_allow_html=True)
    st.markdown("### Platform features")
    cols=st.columns(3)
    for col,title,desc in zip(cols,["AI-assisted screening","Hubli directory","Appointment tracking"],["TensorFlow image classification with clear limitations.","Publicly sourced clinic details that can be maintained by an administrator.","Patient requests, administrator review and status visibility."]):
        with col: st.markdown(f'<div class="card"><h3>{title}</h3><p class="muted">{desc}</p></div>',unsafe_allow_html=True)
    st.caption("Educational project only. Not a medical diagnosis or clinically validated medical device. Appointment requests are not clinic bookings.")

def main():
    # Admin is deliberately available only through ?page=admin, not patient navigation.
    page=st.query_params.get("page","home")
    if page=="admin":
        admin_dashboard(); return
    u=current_user()
    with st.sidebar:
        st.markdown("## 🩺 Skin Health")
        if u:
            st.success(f"Signed in as {u['name']}")
            nav=st.radio("Navigation",["Dashboard","Dermatologist directory","Appointments"],label_visibility="collapsed")
            if st.button("Log out"): logout()
        else:
            nav=st.radio("Navigation",["Home","Patient login","Create account"],label_visibility="collapsed")
        st.divider()
        st.caption("Educational screening · Hubli, Karnataka")
    if u:
        if nav=="Dashboard": patient_dashboard()
        elif nav=="Dermatologist directory": directory()
        else: request_appointment(); my_appointments()
    elif nav=="Home": landing()
    elif nav=="Patient login": login_ui()
    else: register_ui()
    st.divider()
    st.caption("Privacy: account and appointment details are stored in the configured database. Do not upload identifiable images. This demo does not send email, SMS or WhatsApp notifications and does not book directly with clinics.")

if __name__=="__main__":
    connect().close()
    main()
