"""Write the API's OpenAPI document, for the web app's TypeScript types.

``make api-types`` runs it, then ``npm run api:types`` in ``web/``, which
turns the document into ``web/src/api/schema.ts`` with openapi-typescript.
So the web app's types come from the service's own pydantic models and
cannot drift from them unnoticed.

The document is the service's (``create_app().openapi()``) with three
changes:

- the messages of ``WS /api/stream`` are added under ``components.schemas``
  (``StreamResult``, ``StreamAck``, ``StreamError``): OpenAPI describes
  routes, not WebSocket messages;
- the service's description is left out: it holds the limits the service
  was started with, and the types do not need it;
- the settings are the defaults, not the ``OHMSIGHT_API_*`` environment
  variables of the machine it runs on, so the document is the same on every
  machine.

tests/scripts/test_export_openapi.py fails when the committed document is
out of date with the service.

Usage:
    uv run python scripts/export_openapi.py
    make api-types
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel
from pydantic.json_schema import models_json_schema

from ohmsight.api.app import create_app
from ohmsight.api.schemas import StreamAck, StreamError, StreamResult
from ohmsight.api.settings import ServiceSettings
from ohmsight.paths import REPO_ROOT, display_path

DEFAULT_OUTPUT: Final = REPO_ROOT / "web" / "src" / "api" / "openapi.json"
STREAM_MESSAGES: Final[tuple[type[BaseModel], ...]] = (
    StreamResult,
    StreamAck,
    StreamError,
)
REF_TEMPLATE: Final = "#/components/schemas/{model}"


def stream_schemas() -> dict[str, Any]:
    """Return the JSON schemas of the stream's messages and what they use."""
    _, schemas = models_json_schema(
        [(model, "serialization") for model in STREAM_MESSAGES],
        ref_template=REF_TEMPLATE,
    )
    defs: dict[str, Any] = schemas.get("$defs", {})
    return defs


def document() -> dict[str, Any]:
    """Build the OpenAPI document, with the stream's messages added.

    Raises:
        ValueError: If a stream schema has the name of a route schema but
            differs from it: the types would be ambiguous.
    """
    # model_construct: the defaults, without reading the environment.
    app = create_app(ServiceSettings.model_construct())
    openapi = app.openapi()
    openapi["info"].pop("description", None)
    schemas: dict[str, Any] = openapi["components"]["schemas"]
    for name, schema in stream_schemas().items():
        if name in schemas and schemas[name] != schema:
            raise ValueError(
                f"the stream's schema {name} differs from the routes' schema"
                " of that name"
            )
        schemas[name] = schema
    openapi["components"]["schemas"] = dict(sorted(schemas.items()))
    return openapi


def render(openapi: dict[str, Any]) -> str:
    """Return the document as the JSON text that is committed."""
    return json.dumps(openapi, indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status."""
    parser = argparse.ArgumentParser(
        prog="python scripts/export_openapi.py",
        description="Write the API's OpenAPI document for the web app's types.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"where to write it (default {display_path(DEFAULT_OUTPUT)})",
    )
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(render(document()).encode("utf-8"))
    print(f"wrote {display_path(args.output)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
