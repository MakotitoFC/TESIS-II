"""Chatbot por voz y texto con OpenAI API (Function Calling + GPT-Transcribe).

Ejecuta comandos de interfaz ("Modo oscuro", "Modo claro", "Cambia a Inglés", "Switch to Spanish",
navegación a módulos) y responde consultas sobre el motor AP-03 de riego de precisión.
"""
import base64
import binascii
import json
import os
import re
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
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
    {
        "type": "function",
        "function": {
            "name": "start_training",
            "description": (
                "Inicia una corrida de entrenamiento con el dataset más reciente, profundidad sm_10 y modo rápido. "
                "Úsala cuando el usuario pida iniciar, comenzar o ejecutar un entrenamiento."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "enum": ["rf", "xgb", "lstm", "lstm_attn"],
                        "description": "Modelo solicitado; usa rf si el usuario no especifica uno.",
                    },
                },
                "required": ["model"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "Eres el asistente de voz y texto de AP-03, un motor de optimización del riego de precisión con IA híbrida, "
    "balance hídrico FAO-56, MPC con algoritmo genético, PostgreSQL y bitácora de auditoría. "
    "Interpreta las órdenes del usuario y ejecuta la herramienta correspondiente. Cambiar tema o idioma y abrir una sección "
    "son órdenes de navegación/ajustes. Si el usuario pide iniciar entrenamiento, DEBES llamar start_training; "
    "elige el modelo mencionado o rf si no especifica uno. No afirmes que una acción se completó si la herramienta falla. "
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

    training_request = any(
        phrase in low
        for phrase in (
            "iniciar entrenamiento",
            "inicia entrenamiento",
            "comenzar entrenamiento",
            "comienza entrenamiento",
            "entrenar modelo",
            "start training",
            "train model",
        )
    ) or bool(
        re.search(
            r"\b(inici\w*|comenz\w*|empez\w*|ejecut\w*|entren\w*|start|train)\b.{0,30}\b(entren\w*|modelo|training|train)\b",
            low,
        )
    )
    if training_request:
        model = "rf"
        if any(term in low for term in ("lstm-attention", "lstm attention", "atención", "attention")):
            model = "lstm_attn"
        elif "lstm" in low:
            model = "lstm"
        elif any(term in low for term in ("xgboost", "xgb")):
            model = "xgb"
        actions.append({"type": "start_training", "value": model})

    route_map = [
        ("/audit", ("bitácora", "bitacora", "auditoría", "auditoria", "audit", "logs")),
        ("/sim", ("balance hídrico", "balance hidrico", "simulador", "simulación", "simulacion", "simulator", "fao-56", "fao56", "mpc")),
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


def _actions_from_tool_calls(text: str, tool_calls: list[dict[str, Any]]) -> list[dict[str, str]]:
    actions = _fallback_parse_commands(text)
    for tc in tool_calls:
        fn_name = tc["function"]["name"]
        args = json.loads(tc["function"].get("arguments") or "{}")
        if fn_name == "set_theme" and args.get("theme") in ("light", "dark"):
            action = {"type": "set_theme", "value": args["theme"]}
        elif fn_name == "set_language" and args.get("language") in ("es", "en"):
            action = {"type": "set_language", "value": args["language"]}
        elif fn_name == "navigate_to" and args.get("route") in ALLOWED_ROUTES:
            action = {"type": "navigate", "value": args["route"]}
        elif fn_name == "start_training" and args.get("model") in ("rf", "xgb", "lstm", "lstm_attn"):
            action = {"type": "start_training", "value": args["model"]}
        else:
            action = None
        if action and action not in actions:
            actions.append(action)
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
            elif a["type"] == "start_training":
                parts.append(
                    f"Iniciando entrenamiento con {a['value']}."
                    if effective_lang == "es"
                    else f"Starting training with {a['value']}."
                )
        return " ".join(parts)
    if effective_lang == "es":
        return (
            "OPENAI_API_KEY no está configurada en el servidor. Puedo ejecutar comandos directos como "
            "'Modo oscuro', 'Modo claro', 'Cambia a Inglés', 'Cambia a Español' o 'Ir al balance hídrico'. "
            "Configura OPENAI_API_KEY para habilitar respuestas conversacionales completas con OpenAI."
        )
    return (
        "OPENAI_API_KEY is not configured on the server. I can still run direct commands like "
        "'Dark mode', 'Light mode', 'Switch to English', 'Switch to Spanish', or 'Go to water balance'. "
        "Set OPENAI_API_KEY to enable full OpenAI conversational responses."
    )


def _openai_error_detail(response: Any, language: str, operation: str) -> str:
    try:
        payload = response.json()
    except (ValueError, AttributeError):
        payload = {}
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    if not isinstance(error, dict):
        error = {}
    code = str(error.get("code") or error.get("type") or "").lower()
    message = str(error.get("message") or "").lower()
    is_english = language == "en"
    operation_name = {
        "es": {"transcription": "transcripción", "speech": "voz", "chat": "chat"},
        "en": {"transcription": "transcription", "speech": "speech", "chat": "chat"},
    }["en" if language == "en" else "es"][operation]

    if response.status_code == 429:
        if code == "insufficient_quota" or "quota" in message or "billing" in message:
            return (
                f"OpenAI rechazó la solicitud de {operation_name} por cuota o límite de gasto del proyecto asociado a la clave. "
                "Revisa Usage, facturación y el límite de gasto del proyecto en la plataforma de OpenAI."
                if not is_english
                else f"OpenAI rejected the {operation_name} request because of the API key project's quota or spending limit. "
                "Check Usage, billing, and the project's spending limit in the OpenAI platform."
            )
        return (
            f"OpenAI limitó temporalmente las solicitudes de {operation_name}. Espera un momento y vuelve a intentar."
            if not is_english
            else f"OpenAI temporarily rate-limited {operation_name} requests. Wait a moment and try again."
        )
    if response.status_code == 401:
        return (
            "OpenAI rechazó la clave de API. Verifica que el backend esté usando la clave correcta."
            if not is_english
            else "OpenAI rejected the API key. Verify that the backend is using the correct key."
        )
    if response.status_code == 403:
        return (
            f"El proyecto asociado a la clave no tiene permiso para {operation_name} con el modelo configurado."
            if not is_english
            else f"The API key's project is not permitted to use the configured model for {operation_name}."
        )
    code = str(error.get("code") or error.get("type") or "").strip()
    detail = str(error.get("message") or "").strip()
    return f"OpenAI {operation_name} error ({response.status_code}{f' / {code}' if code else ''}){f': {detail}' if detail else ''}"


def _transcription_error_detail(response: Any, language: str) -> str:
    return _openai_error_detail(response, language, "transcription")


def _speech_error_detail(response: Any, language: str) -> str:
    return _openai_error_detail(response, language, "speech")


@router.get("/status")
def chat_status():
    load_dotenv_once()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    return {
        "openai_configured": bool(key),
        "model": model,
        "transcription_model": os.environ.get("OPENAI_TRANSCRIPTION_MODEL", "gpt-transcribe").strip() or "gpt-transcribe",
        "speech_model": os.environ.get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts",
        "voice_transcription_ready": bool(key),
        "voice_speech_ready": bool(key),
    }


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
                raise HTTPException(502, _openai_error_detail(r, req.language, "chat"))
            data = r.json()
            choice = data["choices"][0]["message"]
            tool_calls = choice.get("tool_calls") or []
            actions = _actions_from_tool_calls(req.message, tool_calls)
            no_action_reply = (
                "No entendí la orden. ¿Qué sección o acción necesitas?"
                if req.language == "es"
                else "I didn't understand. Which section or action do you need."
            )
            reply = _fallback_reply(actions, req.language) if actions else (choice.get("content") or no_action_reply)
    except HTTPException as exc:
        actions = _fallback_parse_commands(req.message)
        if exc.status_code == 502 and actions:
            reply = _fallback_reply(actions, req.language)
            log_audit(
                action="CHAT_COMMAND",
                module="chatbot",
                actor="chatbot",
                summary=req.message[:200],
                details={"used_openai": False, "actions": actions, "fallback_reason": exc.detail},
                method="POST",
                path="/api/chat",
                client_ip=ip,
            )
            return {"reply": reply, "actions": actions, "used_openai": False, "model": None}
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
    """Transcribe audio enviado como cuerpo binario o JSON base64 usando GPT-Transcribe."""
    import httpx

    load_dotenv_once()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(400, "OPENAI_API_KEY no configurada para transcripción de audio")

    ctype = (request.headers.get("content-type") or "").lower()
    mime = "audio/webm"
    if "application/json" in ctype:
        body = await request.json()
        try:
            raw = base64.b64decode(body.get("audio_base64", ""), validate=True)
        except (ValueError, TypeError, binascii.Error) as exc:
            raise HTTPException(400, "Formato de audio codificado inválido") from exc
        language = body.get("language", language)
        filename = body.get("filename", filename)
        mime = body.get("mime_type", mime)
    else:
        raw = await request.body()
        if ctype and not ctype.startswith("application/octet-stream"):
            mime = ctype.split(";")[0]

    if not raw or len(raw) > 25 * 1024 * 1024:
        raise HTTPException(400, "Archivo de audio vacío o mayor a 25 MB")

    headers = {"Authorization": f"Bearer {api_key}"}
    mime = mime.split(";", 1)[0].strip() or "audio/webm"
    files = {"file": (filename or "voice.webm", raw, mime)}
    transcription_language = language if language in ("es", "en") else "es"
    model = os.environ.get("OPENAI_TRANSCRIPTION_MODEL", "gpt-transcribe").strip() or "gpt-transcribe"
    data = {"model": model, "languages[]": transcription_language}

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            r = await client.post("https://api.openai.com/v1/audio/transcriptions", headers=headers, files=files, data=data)
            if r.status_code >= 400:
                raise HTTPException(502, _transcription_error_detail(r, language))
            text = r.json().get("text", "").strip()
    except httpx.RequestError as exc:
        raise HTTPException(502, "No se pudo conectar con OpenAI para transcribir el audio") from exc

    ip = request.client.host if request.client else None
    log_audit("VOICE_TRANSCRIBE", "chatbot", actor="usuario", summary=text[:200], method="POST", path="/api/chat/transcribe", client_ip=ip)
    return {"text": text, "used_openai": True}


class SpeechReq(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: Literal["es", "en"] = "es"


@router.post("/speech")
async def generate_speech(req: SpeechReq, request: Request):
    import httpx

    load_dotenv_once()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(400, "OPENAI_API_KEY no configurada para síntesis de voz")

    model = os.environ.get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts"
    payload = {
        "model": model,
        "voice": "coral",
        "input": req.text,
        "instructions": "Habla con claridad y naturalidad en español." if req.language == "es" else "Speak clearly and naturally in English.",
        "response_format": "mp3",
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            response = await client.post("https://api.openai.com/v1/audio/speech", headers=headers, json=payload)
            if response.status_code >= 400:
                raise HTTPException(502, _speech_error_detail(response, req.language))
    except httpx.RequestError as exc:
        raise HTTPException(502, "No se pudo conectar con OpenAI para generar voz") from exc
    if not response.content:
        raise HTTPException(502, "OpenAI no devolvió audio")

    ip = request.client.host if request.client else None
    log_audit("VOICE_SPEECH", "chatbot", actor="chatbot", summary=req.text[:200], method="POST", path="/api/chat/speech", client_ip=ip)
    return Response(content=response.content, media_type="audio/mpeg")
