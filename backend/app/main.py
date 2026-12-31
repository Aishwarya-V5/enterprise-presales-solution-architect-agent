
from fastapi import FastAPI, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from app.api.v1 import oem_products
from app.api.v1 import auth, users, workspaces, projects, documents
from app.api.v1 import knowledge_documents, chats
from app.core.config import settings
from app.database.session import engine


app = FastAPI(
    title="Enterprise Presales Solution Architect Agent",
    description="AI-powered enterprise presales and solution architecture platform.",
    version="0.1.0",
)

# API routers
app.include_router(auth.router, prefix=settings.API_V1_PREFIX)
app.include_router(users.router, prefix=settings.API_V1_PREFIX)
app.include_router(workspaces.router, prefix=settings.API_V1_PREFIX)
app.include_router(knowledge_documents.router, prefix=settings.API_V1_PREFIX)
app.include_router(chats.router, prefix=settings.API_V1_PREFIX)
app.include_router(projects.router, prefix=settings.API_V1_PREFIX)
app.include_router(documents.router, prefix=settings.API_V1_PREFIX)
app.include_router(oem_products.router, prefix=settings.API_V1_PREFIX)

@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    """Check whether the API process is running."""
    return {
        "status": "healthy",
        "service": "enterprise-presales-agent-api",
    }


@app.get("/health/ready", tags=["Health"])
def readiness_check() -> dict[str, str]:
    """Check whether the API can communicate with PostgreSQL."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "connected",
        }

    except SQLAlchemyError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "unhealthy",
                "database": "disconnected",
            },
        )
