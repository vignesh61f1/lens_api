import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

# Adjust path to include the current directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import AIModels
from src.database import VectorDB
from src.searcher import HybridSearcher
from src.collections_db import init_db
from src.api.routers import collections, processing, search
from src.config import COLLECTIONS_DIR

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialization logic
    init_db()
    os.makedirs(COLLECTIONS_DIR, exist_ok=True)
    
    # Initialize shared components and store in app state
    models = AIModels()
    db = VectorDB()
    app.state.models = models
    app.state.db = db
    app.state.searcher = HybridSearcher(models, db)
    
    yield
    
    # Cleanup (if needed)
    pass

app = FastAPI(
    title="Semantic Image Search API",
    description="Refactored Modular API for Image Search and Management",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include modular routers
app.include_router(search.router)
app.include_router(collections.router)
app.include_router(processing.router)

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok"}
