"""Local Streamlit integration smoke test; pass one local H&E patch path."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

# Test-only credentials; no deployed secret is read or altered.
os.environ["APP_USERNAME"] = "local-test"
os.environ["APP_PASSWORD"] = "local-test-password"
import model_runtime
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

print("Starting Streamlit test", flush=True)
test = AppTest.from_file("app.py", default_timeout=30).run()
print("Login rendered", flush=True)
assert not test.exception
test.text_input[0].set_value("local-test")
test.text_input[1].set_value("wrong")
test.button[0].click().run()
assert test.error[0].value == "Incorrect account or password."
test.text_input[1].set_value("local-test-password")
test.button[0].click().run()
assert test.session_state["signed_in"]
data = Path(sys.argv[1]).read_bytes()
upload = UploadedFile(UploadedFileRec("test-image", "test.jpg", "image/jpeg", data), None)
with patch("streamlit.file_uploader", return_value=upload):
    test.run()
    assert not test.exception
    next(b for b in test.button if b.label == "Run assessment").click().run()
    assert not test.exception
    assert test.session_state["result"]["model_version"] == model_runtime.MODEL_VERSION
    assert test.metric[0].label == "Mean model score"
test.run()
assert "result" not in test.session_state
next(b for b in test.button if b.label == "Sign out").click().run()
assert "signed_in" not in test.session_state
print("PASS: invalid login, valid login, upload, real model prediction, result clearing, sign-out")
