"""Local polygon editor. Only the selected draft is written on explicit save."""

import argparse
import io
import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.common import read_json, write_json
from src.data import read_rgb, validate_polygons


def serve(project, port):
    index = read_json(project / "index.json")
    records = [
        (r, project / (r["id"] + ".json"))
        for r in index["rows"]
        if (project / (r["id"] + ".json")).exists()
    ]
    if not records:
        raise ValueError("Нет черновиков")
    page = Path(__file__).with_name("review.html").read_bytes()
    token = secrets.token_urlsafe(20)

    class Handler(BaseHTTPRequestHandler):
        def send(self, data, kind="application/json", status=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def endpoint(self):
            if self.headers.get(
                "Host"
            ) != f"127.0.0.1:{port}" or not self.path.startswith("/" + token + "/"):
                raise ValueError("Откройте ссылку из терминала")
            return self.path.split("/")[2:]

        def do_GET(self):
            try:
                args = self.endpoint()
                if args == [""]:
                    return self.send(page, "text/html; charset=utf-8")
                if args == ["list"]:
                    return self.send(
                        [[r["image"], read_json(path)["status"]] for r, path in records]
                    )
                r, path = records[int(args[1])]
                if args[0] == "item":
                    return self.send({**r, **read_json(path)})
                if args[0] == "image":
                    data = io.BytesIO()
                    image = read_rgb(Path(index["root"]) / r["image"])
                    image.save(data, "JPEG", quality=95)
                    return self.send(data.getvalue(), "image/jpeg")
                self.send_error(404)
            except (IndexError, ValueError, OSError) as exc:
                self.send(str(exc), status=400)

        def do_POST(self):
            try:
                args = self.endpoint()
                if (
                    args[0] != "item"
                    or self.headers.get("Origin") != f"http://127.0.0.1:{port}"
                ):
                    raise ValueError("Недопустимый запрос")
                row, path = records[int(args[1])]
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n < 32000000:
                    raise ValueError("Неверный размер разметки")
                update = json.loads(self.rfile.read(n))
                item = read_json(path)
                state = update["status"]
                if state not in ["approved", "excluded", "draft"]:
                    raise ValueError("Статус не распознан")
                polys = update["polygons"]
                if state == "approved":
                    validate_polygons(polys, row["width"], row["height"])
                    if not polys and not update.get("empty"):
                        raise ValueError("Подтвердите пустой кадр")
                item.update(
                    status=state,
                    polygons=polys,
                    empty=not polys and bool(update.get("empty")),
                )
                write_json(path, item)
                self.send({"ok": True})
            except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
                self.send(str(exc), status=400)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{port}/{token}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--port", type=int, default=8787)
    a = p.parse_args()
    serve(a.project, a.port)
