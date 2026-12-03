# ==============================================================================
# D'Lu Store - AI Experience Backend (FastAPI + Azure AI Projects)
# ==============================================================================
# Requisitos de instalación:
#   pip install fastapi uvicorn "azure-ai-projects>=2.1.0" azure-identity pydantic
#
# Ejecución en Vercel / Producción:
#   Usa DefaultAzureCredential con las variables de entorno:
#   AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET
# ==============================================================================

import os
import logging
from typing import Dict, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# Configuración de logs
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DluStore-Backend")

# Intentar importar los SDKs oficiales de Azure AI
try:
    from azure.identity import DefaultAzureCredential
    from azure.ai.projects import AIProjectClient
    AZURE_SDK_AVAILABLE = True
except ImportError:
    AZURE_SDK_AVAILABLE = False
    logger.warning(
        "El SDK 'azure-ai-projects' no está instalado. "
        "Ejecuta: pip install 'azure-ai-projects>=2.1.0' azure-identity"
    )

# ==============================================================================
# Configuración del Proyecto y Agentes en Azure AI Foundry
# ==============================================================================
AZURE_ENDPOINT = "https://1600169-8994-resource.services.ai.azure.com/api/projects/1600169-8994"

ALLOWED_AGENTS = {
    "DluStore-Ventas-AtencionCliente": {
        "name": "DluStore-Ventas-AtencionCliente",
        "role": "Ventas y Atención al Cliente",
        "description": "Especialista en catálogo tecnológico, cotizaciones, videovigilancia y soporte al cliente."
    },
    "DluStore-Logistica-Inventario": {
        "name": "DluStore-Logistica-Inventario",
        "role": "Logística e Inventario",
        "description": "Especialista en disponibilidad de stock, seguimiento de envíos, despachos y almacenes."
    }
}

# Inicialización de FastAPI
app = FastAPI(
    title="D'Lu Store AI Experience API",
    description="API de conexión con agentes de Azure AI Foundry para D'Lu Store",
    version="1.0.0"
)

# Configurar CORS para permitir peticiones desde cualquier origen
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Almacenamiento en memoria de IDs de conversación por sesión/agente
# Estructura: { "session_id:agent_name": "conversation_id" }
active_conversations: Dict[str, str] = {}

# Cliente global de Azure (reutilizable)
credential = None
project_client = None

if AZURE_SDK_AVAILABLE:
    try:
        # En Vercel toma automáticamente AZURE_TENANT_ID, AZURE_CLIENT_ID y AZURE_CLIENT_SECRET
        credential = DefaultAzureCredential()
        project_client = AIProjectClient(
            endpoint=AZURE_ENDPOINT,
            credential=credential,
            allow_preview=True,
        )
        logger.info("Cliente AIProjectClient inicializado correctamente.")
    except Exception as e:
        logger.error(f"Error al inicializar AIProjectClient: {e}")


# ==============================================================================
# Modelos de Datos (Pydantic)
# ==============================================================================
class ChatRequest(BaseModel):
    agent_name: str = Field(..., description="Nombre del agente en Azure AI")
    message: str = Field(..., min_length=1, max_length=3000, description="Mensaje del usuario")
    session_id: str = Field(default="default-session", description="Identificador de sesión del navegador")
    reset_conversation: bool = Field(default=False, description="Forzar nueva conversación")


class ChatResponse(BaseModel):
    agent_name: str
    response_text: str
    conversation_id: Optional[str] = None
    mode: str = "azure_live"


# ==============================================================================
# Rutas de la API
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Sirve el archivo index.html si se encuentra en el directorio del proyecto."""
    possible_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html"),
        os.path.join(os.getcwd(), "index.html"),
        "index.html",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(
        content="<h1>D'Lu Store Backend Activo</h1><p>Coloca index.html en la misma carpeta que main.py.</p>",
        status_code=200,
    )


@app.get("/api/agents")
async def get_agents():
    """Devuelve la lista de agentes disponibles y el estado de conexión con Azure."""
    return {
        "endpoint": AZURE_ENDPOINT,
        "azure_connected": project_client is not None,
        "agents": ALLOWED_AGENTS
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    """
    Envía un mensaje al agente seleccionado en Azure AI Foundry manteniendo
    el contexto de la conversación mediante OpenAI Responses API.
    """
    if request.agent_name not in ALLOWED_AGENTS:
        raise HTTPException(
            status_code=400,
            detail=f"Agente no válido. Opciones permitidas: {list(ALLOWED_AGENTS.keys())}"
        )

    session_key = f"{request.session_id}:{request.agent_name}"

    # Si no está instalado el SDK o no hay credenciales activas, devolver modo demo controlado
    if project_client is None:
        return ChatResponse(
            agent_name=request.agent_name,
            response_text=(
                f"[Modo Sin Conexión Azure] El servidor FastAPI recibió tu mensaje para "
                f"**{request.agent_name}**: '{request.message}'. "
                f"Revisa tus variables de entorno en Vercel y que tengas instalado `azure-ai-projects>=2.1.0`."
            ),
            conversation_id="offline-session",
            mode="demo"
        )

    try:
        # Vincular el cliente OpenAI al agente específico en Azure AI Foundry
        openai_client = project_client.get_openai_client(agent_name=request.agent_name)

        # Crear una nueva conversación si no existe o si el usuario pidió reiniciar
        if request.reset_conversation or session_key not in active_conversations:
            conversation = openai_client.conversations.create()
            active_conversations[session_key] = conversation.id
            logger.info(f"Nueva conversación creada ({conversation.id}) para {session_key}")

        conversation_id = active_conversations[session_key]

        # Enviar el turno del usuario usando Responses API
        response = openai_client.responses.create(
            conversation=conversation_id,
            input=[{"role": "user", "content": request.message}],
        )

        reply_text = getattr(response, "output_text", None) or "El agente procesó la solicitud sin texto de salida."

        return ChatResponse(
            agent_name=request.agent_name,
            response_text=reply_text,
            conversation_id=conversation_id,
            mode="azure_live"
        )

    except Exception as e:
        logger.error(f"Error al consultar agente {request.agent_name}: {e}")
        # Limpiar conversación si expiró o falló para que el próximo intento cree una nueva
        active_conversations.pop(session_key, None)
        raise HTTPException(
            status_code=500,
            detail=f"Error al comunicarse con Azure AI Foundry ({request.agent_name}): {str(e)}"
        )


@app.post("/api/reset")
async def reset_session(agent_name: str, session_id: str = "default-session"):
    """Elimina el ID de conversación activo para iniciar un hilo limpio."""
    session_key = f"{session_id}:{agent_name}"
    active_conversations.pop(session_key, None)
    return {"status": "ok", "message": f"Conversación reiniciada para {agent_name}"}


if __name__ == "__main__":
    import uvicorn
    # Permite ejecutar directamente con: python main.py
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
