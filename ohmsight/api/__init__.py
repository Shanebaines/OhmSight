"""OhmSight's inference service: a FastAPI app around ``OhmSightPipeline``.

``ohmsight.api.app.create_app`` builds the app; ``make serve`` runs it with
uvicorn. It needs the ``serve`` dependency group. Why it is built this way:
docs/decisions/0023-inference-service.md.
"""
