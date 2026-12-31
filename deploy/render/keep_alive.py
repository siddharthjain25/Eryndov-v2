from flask import Flask
import os

app = Flask(__name__)

@app.route('/')
def home():
    return "Eryndov-v2 Lichess Bot is ALIVE and running on Render!"

def run():
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port)

if __name__ == "__main__":
    run()
