from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.endpoints import router as core_router
from app.api.inference import router as inference_router

app = FastAPI(
    title="SolarSquad AI Safety Intelligence API",
    description="Backend API serving computer vision inference metrics, safety alert logs, and edge camera configurations.",
    version="1.0.0"
)

# Configure CORS for standard web security layout
# Allow communication from our React + Vite frontend on port 5173
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Sub-Routers
app.include_router(core_router, prefix="/api", tags=["EHS Core Services"])
app.include_router(inference_router, prefix="/api", tags=["ML Inference Services"])

@app.get("/")
def read_root():
    """Server status checking endpoint."""
    return {
        "status": "online",
        "service": "SolarSquad AI Safety Engine",
        "documentation": "/docs"
    }
