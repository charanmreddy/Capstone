import datetime as dt
import cv2, numpy as np, pandas as pd, streamlit as st
import pipeline, store

st.set_page_config(page_title="DFU Diagnostic Assistant", page_icon="🩺", layout="wide")
store.init()


@st.cache_resource(show_spinner="Loading models...")
def models_ready():
    return pipeline.get()


def decode(f):
    return None if f is None else cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)


st.title("Diabetic Foot Ulcer - Multimodal Diagnostic Assistant")
models_ready()
tab_new, tab_hist = st.tabs(["New assessment", "Patient history"])

with tab_new:
    label = st.radio("Assessment type", ["Detection (DFU / No DFU)", "Severity Grading"], horizontal=True)
    mode = "detection" if label.startswith("Detection") else "severity"
    if mode == "detection":
        st.caption("Use RGB, thermal and plantar pressure images from the unpaired detection datasets. Any image can be left out.")
        slots = [("rgb", "RGB foot photo"), ("thermal", "Thermal image"), ("plantar", "Plantar pressure image")]
    else:
        st.caption("Use RGB and thermal images of the same patient from STANDUP-type data. Plantar is not used. Any image can be left out.")
        slots = [("rgb", "RGB foot photo"), ("thermal", "Thermal image")]
    with st.form(f"form_{mode}"):
        c1, c2, c3, c4 = st.columns(4)
        name = c1.text_input("Patient name")
        age = c2.number_input("Age", 0, 120, 50)
        glu = c3.number_input("Blood glucose (mg/dL)", 20.0, 800.0, 120.0, step=1.0)
        date = c4.date_input("Date", dt.date.today())
        cols = st.columns(len(slots))
        files = {k: col.file_uploader(t, type=["jpg", "jpeg", "png", "bmp"], key=f"{mode}_{k}") for (k, t), col in zip(slots, cols)}
        go = st.form_submit_button("Run analysis", type="primary")
    if go:
        imgs = {k: decode(f) for k, f in files.items()}
        bad = [k for k, f in files.items() if f is not None and imgs[k] is None]
        imgs = {k: v for k, v in imgs.items() if v is not None}
        if bad:
            st.warning(f"Could not read: {', '.join(bad)} - skipped.")
        if not name.strip():
            st.error("Enter the patient name.")
        elif not imgs:
            st.error("Upload at least one image.")
        else:
            with st.spinner("Analysing..."):
                res = pipeline.predict_detection(**imgs) if mode == "detection" else pipeline.predict_severity(**imgs)
                pid = store.make_pid(name, age)
                vid = store.save_visit(pid, name.strip(), age, glu, str(date), res, {k: store.small_jpg(v) for k, v in imgs.items()})
                cur, pat = store.get_visit(vid), store.get_patient(pid)
                prev = store.prev_visit(pid, vid, mode)
                st.session_state["last"] = dict(pat=pat, cur=cur, prev=prev, pdf=store.make_pdf(pat, cur, prev))
    L = st.session_state.get("last")
    if L:
        cur, prev, pat = L["cur"], L["prev"], L["pat"]
        st.subheader("Result: " + store.MODES[cur["mode"]])
        m1, m2, m3 = st.columns(3)
        m1.metric("Patient ID", pat["pid"])
        if cur["mode"] == "detection":
            m2.metric("Ulcer score (/100)", cur["bin_score"], None if not prev else round(cur["bin_score"] - prev["bin_score"], 1), delta_color="inverse")
            m3.metric("Detection", cur["bin_label"])
            st.dataframe(pd.DataFrame([{"Image": k.title(), "Risk probability": round(v, 3)} for k, v in cur["probs"]["bin"].items()]), hide_index=True)
        else:
            m2.metric("Severity grade", cur["sev_grade"])
            m3.metric("Images used", ", ".join(cur["modalities"]))
            st.dataframe(pd.DataFrame({"Question": store.SEV_ROWS, "Probability": [round(x, 3) for x in cur["probs"]["sev_fused"]]}), hide_index=True)
        st.caption("Images used: " + ", ".join(cur["modalities"]))
        word = "detection" if cur["mode"] == "detection" else "severity"
        if prev:
            st.info(f"Returning patient: compared with the previous {word} visit on {prev['visit_date']}.")
        else:
            st.info(f"First {word} visit for this patient. No previous {word} data to compare.")
        st.download_button("⬇ Download PDF report", L["pdf"], file_name=f"{pat['pid']}_{word}_{cur['visit_date']}.pdf", mime="application/pdf")

with tab_hist:
    q = st.text_input("Search by name or patient ID")
    rows = store.search(q)
    if rows:
        sel = st.selectbox("Patient", [f"{r['pid']} | {r['name']} | age {r['age']}" for r in rows])
        st.dataframe(pd.DataFrame(store.history(sel.split(" | ")[0])), hide_index=True)
    else:
        st.write("No patients yet.")