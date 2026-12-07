
from fastapi import FastAPI

app = FastAPI(
    title="Enterprise Presales Solution Architect Agent",
    description="AI-powered enterprise presales and solution architecture platform.",
    version="0.1.0",
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    return {
        "status": "healthy",
        "service": "enterprise-presales-agent-api",
    }
