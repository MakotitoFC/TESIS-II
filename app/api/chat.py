"""Chatbot por voz y texto con OpenAI API (Function Calling + Whisper).

Ejecuta comandos de interfaz ("Modo oscuro", "Modo claro", "Cambia a Inglés", "Switch to Spanish",
navegación a módulos) y responde consultas sobre el motor AP-03 de riego de precisión.
"""
import base64
import json
import os
import re
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..core.audit import log_audit
from ..core.env import load_dotenv_once

router = APIRouter(prefix="/api/chat", tags=["chatbot"])

ALLOWED_ROUTES = ("/", "/data", "/train", "/eval", "/explain", "/infer", "/tune", "/sim", "/report", "/audit")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_theme",
            "description": "Cambia el tema visual de la aplicación entre modo claro (light) y modo oscuro (dark).",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string", "enum": ["light", "dark"]},
                },
                "required": ["theme"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_language",
            "description": "Cambia el idioma de la interfaz entre español (es) e inglés (en).",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {"type": "string", "enum": ["es", "en"]},
                },
                "required": ["language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate_to",
            "description": "Navega a una sección de la aplicación AP-03.",
            "parameters": {
                "type": "object",
                "properties": {
                    "route": {"type": "string", "enum": list(ALLOWED_ROUTES)},
                },
                "required": ["route"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "Eres el asistente de voz y texto de AP-03, un motor de optimización del riego de precisión con IA híbrida, "
    "balance hídrico FAO-56, MPC con algoritmo genético, PostgreSQL y bitácora de auditoría. "
    "Si el usuario pide cambiar el tema (ej. 'modo oscuro', 'dark mode', 'modo claro', 'light mode'), "
    "cambiar el idioma (ej. 'cambia a inglés', 'switch to English', 'ponlo en español'), o ir a una página "
    "(/data, /train, /eval, /explain, /infer, /tune, /sim, /report, /audit, /), DEBES invocar la herramienta correspondiente. "
    "Responde de forma breve, clara y en el idioma resultante o actual del usuario."
)


class ChatMsg(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatReq(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    language: Literal["es", "en"] = "es"
    theme: Literal["light", "dark"] = "light"
    current_route: str = "/"
    history: list[ChatMsg] = Field(default_factory=list, max_length=12)


def _fallback_parse_commands(text: str) -> list[dict[str, str]]:
    """Reconoce órdenes directas locales cuando OPENAI_API_KEY no está configurada."""
    low = text.lower().strip()
    actions: list[dict[str, str]] = []
    if any(k in low for k in ("modo oscuro", "tema oscuro", "fondo oscuro", "dark mode", "dark theme", "oscuro")):
        actions.append({"type": "set_theme", "value": "dark"})
    elif any(k in low for k in ("modo claro", "tema claro", "fondo claro", "light mode", "light theme", "claro")):
        actions.append({"type": "set_theme", "value": "light"})

    if any(k in low for k in ("inglés", "ingles", "english", "to english", "en inglés")):
        actions.append({"type": "set_language", "value": "en"})
    elif any(k in low for k in ("español", "espanol", "spanish", "to spanish", "en español")):
        actions.append({"type": "set_language", "value": "es"})

    route_map = [
        ("/audit", ("bitácora", "bitacora", "auditoría", "auditoria", "audit", "logs")),
        ("/sim", ("simulador", "simulación", "simulacion", "simulator", "fao-56", "fao56", "mpc")),
        ("/data", ("datos", "dataset", "datasets", "data")),
        ("/train", ("entrenamiento", "entrenar", "train", "training")),
        ("/eval", ("evaluación", "evaluacion", "evaluate", "eval")),
        ("/explain", ("explicabilidad", "explicar", "explain", "explainability")),
        ("/infer", ("inferencia", "pronóstico", "pronostico", "infer", "predict")),
        ("/tune", ("optuna", "afinado", "tune", "tuning")),
        ("/report", ("reportes", "reporte", "informe", "report")),
        ("/", ("inicio", "dashboard", "home")),
    ]
    if any(k in low for k in ("ir a", "abre", "abrir", "navega", "ve a", "llévame", "llevame", "open", "go to", "navigate", "show")):
        for route, kws in route_map:
            if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in kws):
                actions.append({"type": "navigate", "value": route})
                break
    return actions


def _fallback_reply(actions: list[dict[str, str]], lang: str) -> str:
    effective_lang = lang
    for a in actions:
        if a["type"] == "set_language":
            effective_lang = a["value"]
    if actions:
        parts = []
        for a in actions:
            if a["type"] == "set_theme":
                parts.append(
                    ("Tema cambiado a modo oscuro." if a["value"] == "dark" else "Tema cambiado a modo claro.")
                    if effective_lang == "es"
                    else ("Theme switched to dark mode." if a["value"] == "dark" else "Theme switched to light mode.")
                )
            elif a["type"] == "set_language":
                parts.append("Idioma cambiado a Español." if a["value"] == "es" else "Language switched to English.")
            elif a["type"] == "navigate":
                parts.append(f"Navegando a {a['value']}." if effective_lang == "es" else f"Navigating to {a['value']}.")
        return " ".join(parts)
    if effective_lang == "es":
        return (
            "OPENAI_API_KEY no está configurada en el servidor. Puedo ejecutar comandos directos como "
            "'Modo oscuro', 'Modo claro', 'Cambia a Inglés', 'Cambia a Español' o 'Ir al simulador'. "
            "Configura OPENAI_API_KEY para habilitar respuestas conversacionales completas con OpenAI."
        )
    return (
        "OPENAI_API_KEY is not configured on the server. I can still run direct commands like "
        "'Dark mode', 'Light mode', 'Switch to English', 'Switch to Spanish', or 'Go to simulator'. "
        "Set OPENAI_API_KEY to enable full OpenAI conversational responses."
    )


@router.get("/status")
def chat_status():
    load_dotenv_once()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    return {"openai_configured": bool(key), "model": model, "voice_whisper_ready": bool(key)}


@router.post("")
async def chat_message(req: ChatReq, request: Request):
    import httpx

    load_dotenv_once()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    ip = request.client.host if request.client else None

    if not api_key:
        actions = _fallback_parse_commands(req.message)
        reply = _fallback_reply(actions, req.language)
        log_audit(
            action="CHAT_COMMAND" if actions else "CHAT_MESSAGE",
            module="chatbot",
            actor="chatbot",
            summary=req.message[:200],
            details={"used_openai": False, "actions": actions, "reply": reply[:250]},
            method="POST",
            path="/api/chat",
            client_ip=ip,
        )
        return {"reply": reply, "actions": actions, "used_openai": False, "model": None}

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"{SYSTEM_PROMPT}\nEstado actual UI: idioma={req.language}, tema={req.theme}, ruta={req.current_route}."
            ),
        }
    ]
    for m in req.history[-8:]:
        messages.append({"role": m.role, "content": m.content})
    messages.append({"role": "user", "content": req.message})

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "tools": TOOLS, "tool_choice": "auto", "temperature": 0.2}

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            if r.status_code >= 400:
                raise HTTPException(502, f"OpenAI API error ({r.status_code})")
            data = r.json()
            choice = data["choices"][0]["message"]
            actions: list[dict[str, str]] = []
            tool_calls = choice.get("tool_calls") or []
            if tool_calls:
                messages.append(choice)
                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    args = json.loads(tc["function"].get("arguments") or "{}")
                    if fn_name == "set_theme" and args.get("theme") in ("light", "dark"):
                        actions.append({"type": "set_theme", "value": args["theme"]})
                    elif fn_name == "set_language" and args.get("language") in ("es", "en"):
                        actions.append({"type": "set_language", "value": args["language"]})
                    elif fn_name == "navigate_to" and args.get("route") in ALLOWED_ROUTES:
                        actions.append({"type": "navigate", "value": args["route"]})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps({"executed": True, **args}),
                    })
                r2 = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers=headers,
                    json={"model": model, "messages": messages, "temperature": 0.2},
                )
                if r2.status_code < 400:
                    reply = r2.json()["choices"][0]["message"].get("content") or _fallback_reply(actions, req.language)
                else:
                    reply = _fallback_reply(actions, req.language)
            else:
                reply = choice.get("content") or ""
    except HTTPException:
        raise
    except Exception as e:
        log_audit("CHAT_ERROR", "chatbot", actor="chatbot", status="error", summary=str(e)[:200], method="POST", path="/api/chat", client_ip=ip)
        raise HTTPException(502, f"No se pudo conectar con OpenAI: {type(e).__name__}")

    log_audit(
        action="CHAT_COMMAND" if actions else "CHAT_MESSAGE",
        module="chatbot",
        actor="chatbot",
        summary=req.message[:200],
        details={"used_openai": True, "model": model, "actions": actions},
        method="POST",
        path="/api/chat",
        client_ip=ip,
    )
    return {"reply": reply, "actions": actions, "used_openai": True, "model": model}


@router.post("/transcribe")
async def transcribe_audio(request: Request, language: str = "es", filename: str = "voice.webm"):
    """Transcribe audio enviado como cuerpo binario o JSON base64 usando OpenAI Whisper."""
    import httpx

    load_dotenv_once()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(400, "OPENAI_API_KEY no configurada para transcripción Whisper")

    ctype = (request.headers.get("content-type") or "").lower()
    mime = "audio/webm"
    if "application/json" in ctype:
        body = await request.json()
        raw = base64.b64decode(body.get("audio_base64", ""))
        language = body.get("language", language)
        filename = body.get("filename", filename)
        mime = body.get("mime_type", mime)
    else:
        raw = await request.body()
        if ctype and not ctype.startswith("application/octet-stream"):
            mime = ctype.split(";")[0]

    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(400, "Archivo de audio vacío o mayor a 15 MB")

    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": (filename or "voice.webm", raw, mime)}
    data = {"model": "whisper-1", "language": language if language in ("es", "en") else "es"}

    async with httpx.AsyncClient(timeout=45.0) as client:
        r = await client.post("https://api.openai.com/v1/audio/transcriptions", headers=headers, files=files, data=data)
        if r.status_code >= 400:
            raise HTTPException(502, f"OpenAI Whisper error ({r.status_code})")
        text = r.json().get("text", "").strip()

    ip = request.client.host if request.client else None
    log_audit("VOICE_TRANSCRIBE", "chatbot", actor="usuario", summary=text[:200], method="POST", path="/api/chat/transcribe", client_ip=ip)
    return {"text": text, "used_openai": True}
