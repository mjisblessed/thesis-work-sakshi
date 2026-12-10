import hmac
import streamlit as st
from PIL import Image
from config import settings
from model_runtime import ModelNotConfigured, predict

st.set_page_config(page_title="OSCC Image Assessment", page_icon="🔬", layout="centered")

def auth():
    st.title("🔬 OSCC Image Assessment")
    st.caption("Research prototype — private access")
    if not st.session_state.get("signed_in"):
        username = st.text_input("Account")
        password = st.text_input("Password", type="password")
        if st.button("Sign in", type="primary"):
            if not settings.app_password:
                st.error("APP_PASSWORD is missing from the app secrets.")
            elif hmac.compare_digest(username, settings.app_username) and hmac.compare_digest(password, settings.app_password):
                st.session_state.signed_in = True
                st.rerun()
            else:
                st.error("Incorrect account or password.")
        return False
    return True

if auth():
    st.sidebar.write(f"Signed in as {settings.app_username}")
    if st.sidebar.button("Sign out"):
        st.session_state.clear(); st.rerun()
    st.header("Upload an image")
    st.info("Upload a permitted research image. Do not upload identifiable patient information.")
    upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if upload:
        if st.session_state.get("upload_name") != upload.name:
            st.session_state.upload_name = upload.name
            st.session_state.pop("result", None)
        if upload.size > settings.max_upload_mb * 1024 * 1024:
            st.error(f"Image exceeds the {settings.max_upload_mb} MB limit.")
            st.stop()
        try:
            image = Image.open(upload)
            image.load()
        except Exception:
            st.error("This file is not a readable image.")
            st.stop()
        st.image(image, caption=upload.name, use_container_width=True)
        st.caption("Image preview is available. Disease prediction needs the original trained model and preprocessing steps.")
        if st.button("Run assessment", type="primary"):
            try:
                result = predict(image)
                st.session_state.result = result
            except ModelNotConfigured as exc:
                st.info(str(exc))
            except Exception as exc:
                st.error(f"Assessment failed: {exc}")
        result = st.session_state.get("result")
        if result:
            st.success(f"Result: {result['label']}")
            if result["confidence"] is not None:
                st.metric("Confidence", f"{result['confidence']:.1%}")
            st.json(result["probabilities"])
            st.warning("Research output only; not a medical diagnosis.")
