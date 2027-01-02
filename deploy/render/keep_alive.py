from flask import Flask, send_from_directory
import os

# Locate the separate web/ directory (works both on Render and locally)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CANDIDATES = [
    "/app/eryndov/web",
    os.path.normpath(os.path.join(BASE_DIR, "..", "..", "web")),
]
WEB_DIR = next((p for p in CANDIDATES if os.path.isdir(p)), CANDIDATES[0])

app = Flask(__name__, static_folder=WEB_DIR, static_url_path="")


@app.route("/")
def home():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/health")
def health():
    return "OK", 200


def run():
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)


if __name__ == "__main__":
    run()
