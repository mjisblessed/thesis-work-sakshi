import streamlit as st
from PIL import Image
from config import settings
from model_runtime import ModelNotConfigured, predict

st.set_page_config(page_title="OSCC Image Assessment", page_icon="🔬", layout="centered")

def auth():
    st.title("🔬 OSCC Image Assessment")
    st.caption("Research prototype — authenticated access")
    if "session" not in st.session_state:
        mode = st.radio("Account", ["Sign in", "Create account"], horizontal=True)
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.button(mode, type="primary"):
            try:
                from supabase_client import get_client
                client = get_client()
                response = client.auth.sign_in_with_password({"email": email, "password": password}) if mode == "Sign in" else client.auth.sign_up({"email": email, "password": password})
                if response.session:
                    st.session_state.session = response.session
                    st.session_state.user = response.user
                    st.rerun()
                st.success("Account created. Check your email if confirmation is enabled, then sign in.")
            except Exception as exc:
                st.error(str(exc))
        return False
    return True

if auth():
    user = st.session_state.user
    st.sidebar.write(f"Signed in as {user.email}")
    if st.sidebar.button("Sign out"):
        st.session_state.clear(); st.rerun()
    st.header("Upload an image")
    st.info("Upload a permitted research image. Do not upload identifiable patient information.")
    upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    if upload:
        image = Image.open(upload)
        st.image(image, caption=upload.name, use_container_width=True)
        if st.button("Run assessment", type="primary"):
            try:
                result = predict(image)
                st.success(f"Result: {result['label']}")
                if result["confidence"] is not None:
                    st.metric("Confidence", f"{result['confidence']:.1%}")
                st.json(result["probabilities"])
                st.warning("Research output only; not a medical diagnosis.")
                # Persistence is intentionally opt-in after the model is validated.
                if st.checkbox("Save image and result to Supabase"):
                    from supabase_client import get_client, save_prediction
                    save_prediction(get_client(), str(user.id), upload.getvalue(), result)
                    st.success("Saved to Supabase.")
            except ModelNotConfigured as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Assessment failed: {exc}")
