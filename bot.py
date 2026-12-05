import base64
import binascii
import json
import logging
import os
import sqlite3
from contextlib import closing
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import DependencyError, PdfReadError

load_dotenv()
logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]
REPLIED_LABEL = "Resume-Replied"
REPLY_DB_PATH = Path(os.getenv("REPLY_DB_PATH") or Path(__file__).with_name("resume_replies.sqlite3"))
HR_NAME = os.getenv("HR_NAME", "Satyam Gupta")
COMPANY_NAME = os.getenv("COMPANY_NAME", "LumiRaptors")


class CandidateInfo(BaseModel):
    is_resume_application: bool = Field(
        description="True if this email and attached PDF are a job/internship resume or portfolio submission."
    )
    candidate_name: str = Field(
        description="Candidate's full name (or first name) extracted from resume/email. Use 'Candidate' if unclear."
    )
    applied_post: str = Field(
        description="The job role, internship, or position the candidate is applying for (e.g., 'Frontend Developer', 'Python Intern'). Use 'the open position' if not mentioned."
    )


class BotState(TypedDict):
    message_id: str
    thread_id: str
    rfc_message_id: str
    sender_email: str
    subject: str
    email_body: str
    pdf_text: str
    is_resume_application: bool
    candidate_name: str
    applied_post: str
    result_log: str


def get_gmail_service():
    token_json_env = os.getenv("GMAIL_TOKEN_JSON")
    if token_json_env:
        creds = Credentials.from_authorized_user_info(json.loads(token_json_env), SCOPES)
    elif os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    else:
        raise RuntimeError("Missing token.json or GMAIL_TOKEN_JSON environment variable.")

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        if not token_json_env and os.path.exists("token.json"):
            with open("token.json", "w", encoding="utf-8") as f:
                f.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


def get_or_create_label(service, label_name: str) -> str:
    labels = service.users().labels().list(userId="me").execute().get("labels", [])
    for lbl in labels:
        if lbl["name"] == label_name:
            return lbl["id"]
    created = (
        service.users()
        .labels()
        .create(
            userId="me",
            body={
                "name": label_name,
                "labelListVisibility": "labelShow",
                "messageListVisibility": "show",
            },
        )
        .execute()
    )
    return created["id"]


def parse_message_payload(service, msg_id: str, payload: dict) -> tuple[str, str]:
    body_text = ""
    pdf_texts = []
    stack = [payload]

    while stack:
        part = stack.pop()
        if "parts" in part:
            stack.extend(part["parts"])
            continue

        mime_type = part.get("mimeType", "")
        filename = part.get("filename", "")
        body = part.get("body", {})

        if mime_type == "text/plain" and "data" in body:
            decoded = base64.urlsafe_b64decode(body["data"]).decode("utf-8", errors="ignore")
            body_text += decoded + "\n"

        elif filename.lower().endswith(".pdf") and "attachmentId" in body:
            attachment = (
                service.users()
                .messages()
                .attachments()
                .get(userId="me", messageId=msg_id, id=body["attachmentId"])
                .execute()
            )
            try:
                pdf_bytes = base64.urlsafe_b64decode(attachment["data"])
                reader = PdfReader(BytesIO(pdf_bytes))
                extracted_pages = [page.extract_text() or "" for page in reader.pages[:2]]
            except (PdfReadError, DependencyError, binascii.Error) as exc:
                logger.warning(
                    "Skipping unreadable PDF in Gmail message %s (%s)",
                    msg_id,
                    type(exc).__name__,
                )
                continue
            pdf_texts.append("\n".join(extracted_pages))

    return body_text.strip(), "\n".join(pdf_texts).strip()


def fetch_email_node(state: BotState) -> dict:
    service = get_gmail_service()
    msg = service.users().messages().get(userId="me", id=state["message_id"], format="full").execute()
    headers = {h["name"].lower(): h["value"] for h in msg["payload"]["headers"]}
    body_text, pdf_text = parse_message_payload(service, state["message_id"], msg["payload"])

    return {
        "thread_id": msg["threadId"],
        "rfc_message_id": headers.get("message-id", ""),
        "sender_email": headers.get("from", ""),
        "subject": headers.get("subject", "Application Submission"),
        "email_body": body_text[:2000],
        "pdf_text": pdf_text[:4500],
    }


def extract_candidate_node(state: BotState) -> dict:
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0)
    structured_llm = llm.with_structured_output(CandidateInfo)

    prompt = (
        "Analyze the following incoming email and attached PDF resume text.\n"
        "1. Decide if this is a job/internship application or resume submission.\n"
        "If no PDF text is available, classify it as an application only if the subject or email body clearly indicates one.\n"
        "2. Extract the candidate's name.\n"
        "3. Extract the specific post/role they applied for (check email subject, email body, and resume headline/objective).\n\n"
        f"Subject: {state['subject']}\n"
        f"From: {state['sender_email']}\n"
        f"Email Body:\n{state['email_body']}\n\n"
        f"PDF Resume Text:\n{state['pdf_text']}"
    )

    parsed: CandidateInfo = structured_llm.invoke(prompt)
    return {
        "is_resume_application": parsed.is_resume_application,
        "candidate_name": parsed.candidate_name.strip(),
        "applied_post": parsed.applied_post.strip(),
    }


def should_reply(state: BotState) -> str:
    return "send_reply" if state["is_resume_application"] else END


def send_reply_node(state: BotState) -> dict:

    reply_body = (
        f"Hi {state['candidate_name']},\n\n"
        f"Thank you for sharing your resume and portfolio with us for the {state['applied_post']} position! "
        f"The hiring team at {COMPANY_NAME} will review your application and get back to you shortly.\n\n"
        "In the meantime, please let us know your preferred dates and times for a brief call "
        "so we can discuss your experience and the role further.\n\n"
        "Best regards,\n\n"
        f"{HR_NAME}\n"
        f"{COMPANY_NAME} Recruitment Team"
    )

    msg = EmailMessage()
    msg["To"] = state["sender_email"]
    msg["Subject"] = (
        state["subject"] if state["subject"].lower().startswith("re:") else f"Re: {state['subject']}"
    )
    if state["rfc_message_id"]:
        msg["In-Reply-To"] = state["rfc_message_id"]
        msg["References"] = state["rfc_message_id"]
    msg.set_content(reply_body)

    raw_encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
    thread_id = state["thread_id"]
    service = get_gmail_service()
    send_request = service.users().messages().send(
        userId="me",
        body={"raw": raw_encoded, "threadId": thread_id},
    )

    with closing(sqlite3.connect(REPLY_DB_PATH, timeout=10)) as db:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS replies "
                "(thread_id TEXT PRIMARY KEY, sent INTEGER NOT NULL DEFAULT 0)"
            )
            claimed = db.execute(
                "INSERT INTO replies (thread_id) VALUES (?) ON CONFLICT(thread_id) DO NOTHING",
                (thread_id,),
            ).rowcount == 1

        if claimed:
            # Keep the claim if Gmail's delivery result is uncertain.
            send_request.execute(num_retries=0)
            with db:
                db.execute("UPDATE replies SET sent = 1 WHERE thread_id = ?", (thread_id,))
        elif not db.execute(
            "SELECT sent FROM replies WHERE thread_id = ?", (thread_id,)
        ).fetchone()[0]:
            return {
                "result_log": f"Skipped thread {thread_id}: reply in progress or delivery needs review."
            }

    label_id = get_or_create_label(service, REPLIED_LABEL)
    service.users().threads().modify(
        userId="me",
        id=thread_id,
        body={"addLabelIds": [label_id]},
    ).execute()

    if not claimed:
        return {"result_log": f"Restored reply label for thread {thread_id}."}

    return {
        "result_log": f"Replied to {state['candidate_name']} for '{state['applied_post']}' ({state['sender_email']})"
    }
    
def create_resume_graph():
    workflow = StateGraph(BotState)
    workflow.add_node("fetch_email", fetch_email_node)
    workflow.add_node("extract_candidate", extract_candidate_node)
    workflow.add_node("send_reply", send_reply_node)

    workflow.add_edge(START, "fetch_email")
    workflow.add_edge("fetch_email", "extract_candidate")
    workflow.add_conditional_edges(
        "extract_candidate",
        should_reply,
        {"send_reply": "send_reply", END: END},
    )
    workflow.add_edge("send_reply", END)
    return workflow.compile()


def process_new_resumes() -> list[str]:
    service = get_gmail_service()
    query = f"is:unread has:attachment filename:pdf -label:{REPLIED_LABEL}"
    response = service.users().messages().list(userId="me", q=query, maxResults=15).execute()
    messages = response.get("messages", [])

    if not messages:
        return ["No new unread PDF resumes found."]

    graph = create_resume_graph()
    processed_threads = set()
    logs = []

    for item in messages:
        thread_id = item["threadId"]
        if thread_id in processed_threads:
            continue
        processed_threads.add(thread_id)

        final_state = graph.invoke({"message_id": item["id"]})
        logs.append(final_state.get("result_log", f"Skipped non-resume email: {item['id']}"))

    return logs


if __name__ == "__main__":
    for entry in process_new_resumes():
        print(entry)
