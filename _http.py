"""3つのサーバで共通に使う、標準ライブラリだけの小さな JSON API の土台。"""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

ALLOWED_ORIGINS = {"http://localhost:8000", "http://127.0.0.1:8000"}

# POST の処理関数の形。body の辞書を受け取り (status, payload, 結果の一言) を返す。
RouteHandler = Callable[[dict[str, Any]], tuple[int, dict[str, Any], str]]


def make_handler(role: str, routes: dict[str, RouteHandler]) -> type[BaseHTTPRequestHandler]:
    """routes は {"/path": 関数(body: dict) -> (status, dict, 結果の一言)}。

    Args:
        role: サーバの役割名(現在は表示に使わない)。
        routes: パスからルート処理関数への対応。

    Returns:
        リクエストを routes に振り分けるハンドラのクラス。
    """

    class Handler(BaseHTTPRequestHandler):
        """JSON API のリクエストを routes の関数に振り分けるハンドラ。"""

        def _cors(self) -> None:
            """許可された Origin からの要求にだけ CORS ヘッダを付ける。"""
            origin = self.headers.get("Origin")
            if origin is not None and origin in ALLOWED_ORIGINS:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            """JSON レスポンスを組み立ててクライアントに返す。

            Args:
                status: HTTP ステータスコード。
                payload: JSON にして返す辞書。
            """
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:
            """CORS のプリフライトに 204 で応答する。"""
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_POST(self) -> None:
            """POST の JSON body を routes の関数に渡し、結果を返す。

            失敗は学習用に内容をそのまま 400 で返す。
            """
            fn = routes.get(self.path)
            if fn is None:
                return self._send(404, {"error": "not_found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                status, payload, _note = fn(body)
            except Exception as exc:  # 学習用なので、失敗は内容をそのまま返す
                status, payload = 400, {"error": "bad_request", "detail": str(exc)}
            self._send(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # 既定のアクセスログは出さない
            """アクセスログを出さない。

            Args:
                format: ログの書式文字列(使わない)。
                *args: 書式に埋め込む値(使わない)。
            """

    return Handler


def serve(role: str, port: int, routes: dict[str, RouteHandler]) -> ThreadingHTTPServer:
    """指定ポートで待ち受けるサーバを作る。

    Args:
        role: サーバの役割名(現在は表示に使わない)。
        port: 待ち受けるポート。
        routes: パスからルート処理関数への対応。

    Returns:
        起動準備のできた HTTP サーバ。

    Raises:
        SystemExit: ポートを開けないとき。使用中の可能性を伝えて終了する。
    """
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), make_handler(role, routes))
    except OSError as exc:
        sys.exit(f"ポート {port} を開けません({exc})。ほかのプログラムが使っていないか確認してください。")
