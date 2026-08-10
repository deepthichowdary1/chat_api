from fastapi import (
    FastAPI,
    Depends,
    Request,
    Form,
    HTTPException,
    Response
)

from fastapi.responses import (
    HTMLResponse,
    RedirectResponse
)

from fastapi.templating import Jinja2Templates

from sqlalchemy.orm import Session

from database import (
    SessionLocal,
    engine,
    Base
)

from models import User, Task

from passlib.context import CryptContext

import base64
import os
import requests
from dotenv import load_dotenv

from rag.vector_store import (
    create_collection,
    add_task_to_qdrant,
    delete_task_from_qdrant,
    search_tasks,
)

from schemas import ChatRequest, ChatResponse

load_dotenv()

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "mistral"
)


# ============================================================
# WEBAUTHN IMPORTS
# ============================================================

from webauthn import (
    generate_registration_options,
    verify_registration_response,
    generate_authentication_options,
    verify_authentication_response,
    options_to_json
)

from webauthn.helpers.structs import (
    PublicKeyCredentialDescriptor,
    AuthenticatorSelectionCriteria,
    UserVerificationRequirement
)


# ============================================================
# WEBAUTHN CONFIGURATION
# ============================================================

# For local development:
RP_ID = "localhost"

RP_NAME = "My Tasks"

ORIGIN = "http://localhost:8000"

# ============================================================
# CREATE DATABASE TABLES
# ============================================================

Base.metadata.create_all(bind=engine)


# ============================================================
# FASTAPI APP
# ============================================================

app = FastAPI()


# ============================================================
# TEMPLATES
# ============================================================

templates = Jinja2Templates(
    directory="templates"
)


# ============================================================
# PASSWORD HASHING
# ============================================================

pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto"
)


# ============================================================
# DATABASE DEPENDENCY
# ============================================================

def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()


# ============================================================
# WEBAUTHN CHALLENGE STORE
# ============================================================

# Fine for local development.
# For production, use Redis/database storage.
current_challenge = {}


# ============================================================
# HELPER - GET CURRENT USER
# ============================================================

def get_current_user(
    request: Request,
    db: Session
):
    user_id = request.cookies.get("user_id")

    if not user_id:
        return None

    try:
        user_id_int = int(user_id)
    except (ValueError, TypeError):
        return None

    return (
        db.query(User)
        .filter(User.id == user_id_int)
        .first()
    )


# ============================================================
# REGISTER PAGE
# ============================================================

@app.get(
    "/register",
    response_class=HTMLResponse
)
def register_page(
    request: Request
):

    return templates.TemplateResponse(
        request,
        "register.html",
        {
            "error": None
        }
    )
@app.get("/setup-touch-id", response_class=HTMLResponse)
def setup_touch_id(
    request: Request,
    db: Session = Depends(get_db)
):
    user = get_current_user(request, db)

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    return templates.TemplateResponse(
        request,
        "setup_touch_id.html",
        {
            "user": user
        }
    )

# ============================================================
# REGISTER USER
# ============================================================

@app.post("/register")
def register(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    username = username.strip()

    if not username:
        return templates.TemplateResponse(
            request,
            "register.html",
            {
                "error": "Username cannot be empty",
                "username": username
            }
        )

    if not password:
        return templates.TemplateResponse(
            request,
            "register.html",
            {
                "error": "Password cannot be empty",
                "username": username
            }
        )

    # Check existing user
    existing_user = (
        db.query(User)
        .filter(User.username == username)
        .first()
    )

    if existing_user:
        return templates.TemplateResponse(
            request,
            "register.html",
            {
                "error": "Username already exists",
                "username": username
            }
        )

    # Hash password
    hashed_password = pwd_context.hash(password)

    # Create user
    user = User(
        username=username,
        hashed_password=hashed_password
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    # Automatically log the new user in
    response = RedirectResponse(
        url="/setup-touch-id",
        status_code=303
    )

    response.set_cookie(
        key="user_id",
        value=str(user.id),
        httponly=True,
        samesite="lax"
    )

    return response

# ============================================================
# LOGIN PAGE
# ============================================================

@app.get(
    "/login",
    response_class=HTMLResponse
)
def login_page(
    request: Request
):

    return templates.TemplateResponse(
        request,
        "login.html",
        {
            "error": None
        }
    )


# ============================================================
# LOGIN USER
# ============================================================

@app.post("/login")
def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):

    username = username.strip()

    user = (
        db.query(User)
        .filter(User.username == username)
        .first()
    )

    if not user:
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "error": "User not found",
                "username": username
            }
        )

    # Verify password
    try:
        password_valid = pwd_context.verify(
            password,
            user.hashed_password
        )
    except Exception:
        password_valid = False

    if not password_valid:
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "error": "Incorrect password",
                "username": username
            }
        )

    # Successful login
    response = RedirectResponse(
        url="/",
        status_code=303
    )

    response.set_cookie(
        key="user_id",
        value=str(user.id),
        httponly=True,
        samesite="lax"
    )

    return response


# ============================================================
# LOGOUT
# ============================================================

@app.get("/logout")
def logout():

    response = RedirectResponse(
        url="/login",
        status_code=303
    )

    response.delete_cookie("user_id")

    return response


# ============================================================
# HOME PAGE
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
def read_index(
    request: Request,
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    tasks = []

    if user:
        tasks = (
            db.query(Task)
            .filter(Task.owner_id == user.id)
            .order_by(Task.id.desc())
            .all()
        )

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "tasks": tasks,
            "user": user
        }
    )


# ============================================================
# ADD TASK PAGE
# ============================================================

@app.get(
    "/add-task",
    response_class=HTMLResponse
)
def add_task_page(
    request: Request,
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    return templates.TemplateResponse(
        request,
        "add_task.html",
        {
            "user": user
        }
    )


# ============================================================
# ADD TASK
# ============================================================

@app.post("/tasks")
def add_task(
    request: Request,
    title: str = Form(...),
    description: str = Form(""),
    deadline: str = Form(""),
    category: str = Form(""),
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    title = title.strip()

    if not title:
        return RedirectResponse(
            url="/add-task",
            status_code=303
        )

    task = Task(
        title=title,
        description=description.strip() or None,
        deadline=deadline or None,
        category=category or None,
        completed=False,
        owner_id=user.id
    )

    db.add(task)
    db.commit()
    db.refresh(task)

    # Keep the RAG/vector index synchronized with SQLite.
    try:
        add_task_to_qdrant(task)
    except Exception as exc:
        print(f"[RAG] Failed to index task {task.id}: {exc}")

    return RedirectResponse(
        url="/",
        status_code=303
    )


# ============================================================
# TOGGLE TASK
# ============================================================

@app.post(
    "/tasks/{task_id}/toggle"
)
def toggle_task(
    task_id: int,
    request: Request,
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    task = (
        db.query(Task)
        .filter(
            Task.id == task_id,
            Task.owner_id == user.id
        )
        .first()
    )

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Task not found"
        )

    task.completed = not task.completed

    db.commit()
    db.refresh(task)

    # Re-index because completion status is part of the RAG text.
    try:
        add_task_to_qdrant(task)
    except Exception as exc:
        print(f"[RAG] Failed to update vector for task {task.id}: {exc}")

    return RedirectResponse(
        url="/",
        status_code=303
    )


# ============================================================
# UPDATE TASK
# ============================================================

@app.post(
    "/tasks/{task_id}/update"
)
def update_task(
    task_id: int,
    request: Request,
    title: str = Form(...),
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    task = (
        db.query(Task)
        .filter(
            Task.id == task_id,
            Task.owner_id == user.id
        )
        .first()
    )

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Task not found"
        )

    title = title.strip()

    if not title:
        return RedirectResponse(
            url="/",
            status_code=303
        )

    task.title = title

    db.commit()
    db.refresh(task)

    # Re-index the updated task.
    try:
        add_task_to_qdrant(task)
    except Exception as exc:
        print(f"[RAG] Failed to update vector for task {task.id}: {exc}")

    return RedirectResponse(
        url="/",
        status_code=303
    )


# ============================================================
# DELETE TASK
# ============================================================

@app.post(
    "/tasks/{task_id}/delete"
)
def delete_task(
    task_id: int,
    request: Request,
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    task = (
        db.query(Task)
        .filter(
            Task.id == task_id,
            Task.owner_id == user.id
        )
        .first()
    )

    if not task:
        raise HTTPException(
            status_code=404,
            detail="Task not found"
        )

    db.delete(task)
    db.commit()

    # Remove the deleted task from the vector store.
    try:
        delete_task_from_qdrant(task_id)
    except Exception as exc:
        print(f"[RAG] Failed to delete vector for task {task_id}: {exc}")

    return RedirectResponse(
        url="/",
        status_code=303
    )



# ============================================================
# AI TODO CHAT / RAG
# ============================================================

@app.get(
    "/chat",
    response_class=HTMLResponse
)
def chat_page(
    request: Request,
    db: Session = Depends(get_db)
):
    """
    Render the AI Todo Assistant page.
    """
    user = get_current_user(request, db)

    if not user:
        return RedirectResponse(
            url="/login",
            status_code=303
        )

    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "user": user
        }
    )


def ask_llm(
    question: str,
    context: str
) -> str:
    """
    Send the retrieved Todo context and user question
    to the local Mistral model running through Ollama.
    """

    prompt = f"""
You are an AI Todo Assistant.

You help the logged-in user understand their personal todo list.

Answer using ONLY the TODO CONTEXT below.
Do not invent tasks, dates, categories, deadlines, or statuses.

If the context does not contain enough information, say:
"I don't have enough information in your todo list to answer that."

Be concise and useful.

TODO CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    return data["response"].strip()


@app.post(
    "/chat",
    response_model=ChatResponse
)
def chat(
    chat_request: ChatRequest,
    request: Request,
    db: Session = Depends(get_db)
):
    """
    RAG chat endpoint.

    1. Identify the logged-in user.
    2. Semantically search that user's tasks in Qdrant.
    3. Send the retrieved tasks to Mistral/Ollama.
    4. Return the generated answer and sources.
    """

    user = get_current_user(request, db)

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Please login first"
        )

    question = chat_request.message.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    try:
        search_results = search_tasks(
            query=question,
            owner_id=user.id,
            limit=5
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant search failed: {str(exc)}"
        )

    context_parts = []
    sources = []

    for result in search_results:
        payload = result.payload or {}

        text = payload.get("text")

        if not text:
            continue

        context_parts.append(text)

        sources.append({
            "task_id": payload.get("task_id"),
            "title": payload.get("title"),
            "completed": payload.get("completed"),
            "score": round(float(result.score), 4)
        })

    if not context_parts:
        return ChatResponse(
            answer="I couldn't find any relevant tasks in your todo list.",
            sources=[]
        )

    context = "\n\n".join(context_parts)

    try:
        answer = ask_llm(
            question=question,
            context=context
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Could not connect to Ollama. "
                "Make sure Ollama is running and the Mistral model is installed. "
                f"Details: {str(exc)}"
            )
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unexpected Ollama response: {str(exc)}"
        )

    return ChatResponse(
        answer=answer,
        sources=sources
    )


@app.get("/health")
def health():
    """
    Simple health endpoint for the Todo/RAG application.
    """
    return {
        "status": "ok",
        "llm": OLLAMA_MODEL,
        "qdrant": "configured"
    }


# ============================================================
# WEBAUTHN - REGISTER OPTIONS
# ============================================================

@app.get("/webauthn/register-options")
def webauthn_register_options(
    request: Request,
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Not logged in"
        )

    options = generate_registration_options(
        rp_id=RP_ID,
        rp_name=RP_NAME,
        user_id=str(user.id).encode(),
        user_name=user.username,
        authenticator_selection=AuthenticatorSelectionCriteria(
            user_verification=UserVerificationRequirement.REQUIRED
        )
    )

    current_challenge[user.id] = options.challenge

    return Response(
        content=options_to_json(options),
        media_type="application/json"
    )


# ============================================================
# WEBAUTHN - VERIFY REGISTRATION
# ============================================================

@app.post("/webauthn/register-verify")
async def webauthn_register_verify(
    request: Request,
    db: Session = Depends(get_db)
):

    user = get_current_user(
        request,
        db
    )

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Not logged in"
        )

    if user.id not in current_challenge:
        raise HTTPException(
            status_code=400,
            detail="Registration challenge expired"
        )

    body = await request.json()

    try:

        verification = verify_registration_response(
            credential=body,
            expected_challenge=current_challenge[user.id],
            expected_rp_id=RP_ID,
            expected_origin=ORIGIN
        )

    except Exception as exc:

        raise HTTPException(
            status_code=400,
            detail=f"Touch ID registration failed: {str(exc)}"
        )

    user.webauthn_credential_id = (
        base64.b64encode(
            verification.credential_id
        ).decode()
    )

    user.webauthn_public_key = (
        base64.b64encode(
            verification.credential_public_key
        ).decode()
    )

    user.webauthn_sign_count = (
        verification.sign_count
    )

    db.commit()

    # Remove used challenge
    current_challenge.pop(
        user.id,
        None
    )

    return {
        "status": "ok"
    }


# ============================================================
# WEBAUTHN - LOGIN OPTIONS
# ============================================================

@app.get("/webauthn/login-options")
def webauthn_login_options(
    username: str,
    db: Session = Depends(get_db)
):

    username = username.strip()

    user = (
        db.query(User)
        .filter(User.username == username)
        .first()
    )

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if not user.webauthn_credential_id:
        raise HTTPException(
            status_code=404,
            detail="No Touch ID credential registered for this user"
        )

    options = generate_authentication_options(
        rp_id=RP_ID,
        allow_credentials=[
            PublicKeyCredentialDescriptor(
                id=base64.b64decode(
                    user.webauthn_credential_id
                )
            )
        ],
        user_verification=UserVerificationRequirement.REQUIRED
    )

    current_challenge[user.id] = (
        options.challenge
    )

    return Response(
        content=options_to_json(options),
        media_type="application/json"
    )


# ============================================================
# WEBAUTHN - VERIFY LOGIN
# ============================================================

@app.post("/webauthn/login-verify")
async def webauthn_login_verify(
    request: Request,
    db: Session = Depends(get_db)
):

    body = await request.json()

    username = body.pop(
        "username",
        None
    )

    if not username:
        raise HTTPException(
            status_code=400,
            detail="Username is required"
        )

    user = (
        db.query(User)
        .filter(User.username == username)
        .first()
    )

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User not found"
        )

    if not user.webauthn_public_key:
        raise HTTPException(
            status_code=404,
            detail="No Touch ID credential registered"
        )

    if user.id not in current_challenge:
        raise HTTPException(
            status_code=400,
            detail="Authentication challenge expired"
        )

    try:

        verification = verify_authentication_response(
            credential=body,
            expected_challenge=current_challenge[user.id],
            expected_rp_id=RP_ID,
            expected_origin=ORIGIN,
            credential_public_key=base64.b64decode(
                user.webauthn_public_key
            ),
            credential_current_sign_count=user.webauthn_sign_count
        )

    except Exception as exc:

        raise HTTPException(
            status_code=401,
            detail=f"Touch ID authentication failed: {str(exc)}"
        )

    user.webauthn_sign_count = verification.new_sign_count

    db.commit()

        # Remove used challenge
    current_challenge.pop(
    user.id,
    None
    )

    # Return JSON instead of redirecting
    response = Response(
        content='{"status":"ok"}',
        media_type="application/json"
    )

    # Create login cookie
    response.set_cookie(
        key="user_id",
        value=str(user.id),
        httponly=True,
        samesite="lax"
    )

    return response