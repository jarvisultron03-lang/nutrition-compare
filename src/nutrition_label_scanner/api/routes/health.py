from fastapi import APIRouter, Request, Response, status

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def liveness() -> dict[str, str]:
    """Report whether the API process is responding."""
    return {"status": "ok"}


@router.get("/ready")
def readiness(request: Request, response: Response) -> dict[str, str]:
    """Report whether required inference resources are initialized."""
    detector = getattr(request.app.state, "detector", None)
    ocr_engine = getattr(request.app.state, "ocr_engine", None)

    if detector is None or ocr_engine is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready"}

    return {"status": "ready"}
