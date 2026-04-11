import os
import sys
import json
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
from src.api.routers import collections, processing, search, analytics
from src.config import COLLECTIONS_DIR

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    os.makedirs(COLLECTIONS_DIR, exist_ok=True)
    
    try:
        import nltk
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    except Exception as e:
        print(f"Failed to download NLTK data: {e}")
    
    models = AIModels()
    db = VectorDB()
    app.state.models = models
    app.state.db = db
    app.state.searcher = HybridSearcher(models, db)
    
    yield
    
    # Cleanup (if needed)
    pass

app = FastAPI(
    title="Lens - Image AI",
    description="API for Image AI",
    version="1.0.0",
    lifespan=lifespan
)

_raw_origins = os.getenv("ALLOWED_ORIGINS", '["http://localhost:5173","http://localhost:3000"]')
_allowed_origins = json.loads(_raw_origins)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["*"],
)

# routes
app.include_router(search.router)
app.include_router(collections.router)
app.include_router(processing.router)
app.include_router(analytics.router)

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok"}
