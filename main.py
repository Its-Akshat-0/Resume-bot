import os
from secrets import compare_digest
from fastapi import FastAPI, Header, HTTPException
from bot import process_new_resumes

app = FastAPI(title="LumiRaptors Resume Auto-Reply Agent")


@app.get("/")
def health_check():
    return {"status": "running", "service": "LumiRaptors Resume Bot"}


@app.api_route("/check-resumes", methods=["GET", "POST"])
def trigger_resume_check(x_cron_secret: str | None = Header(default=None)):
    expected_secret = os.getenv("CRON_SECRET")
    if not expected_secret or not expected_secret.strip():
        raise HTTPException(status_code=503, detail="Resume trigger is not configured")
    if x_cron_secret is None or not compare_digest(
        x_cron_secret.encode("utf-8"), expected_secret.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Invalid cron secret")

    logs = process_new_resumes()
    return {"status": "completed", "actions": logs}
