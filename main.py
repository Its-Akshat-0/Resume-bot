import os
from fastapi import FastAPI, Header, HTTPException
from bot import process_new_resumes

app = FastAPI(title="LumiRaptors Resume Auto-Reply Agent")


@app.get("/")
def health_check():
    return {"status": "running", "service": "LumiRaptors Resume Bot"}


@app.api_route("/check-resumes", methods=["GET", "POST"])
def trigger_resume_check(x_cron_secret: str | None = Header(default=None)):
    expected_secret = os.getenv("CRON_SECRET")
    if expected_secret and x_cron_secret != expected_secret:
        raise HTTPException(status_code=401, detail="Invalid cron secret")

    logs = process_new_resumes()
    return {"status": "completed", "actions": logs}