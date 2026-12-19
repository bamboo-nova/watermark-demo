"""デモ一式を起動する: 画面(8000)、提供者(8001)、第三者(8002)。止めるときは Ctrl+C。

    python run_demo.py            # 起動してブラウザを開く
    python run_demo.py --no-browser
"""
from __future__ import annotations

import functools
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import provider_server
import third_party_server

UI_PORT = 8000
WEB_DIR = Path(__file__).parent / "web"


class QuietStatic(SimpleHTTPRequestHandler):
    """web/ の静的ファイルを配る、アクセスログを出さないハンドラ。"""

    def log_message(self, format: str, *args: Any) -> None:
        """アクセスログを出さない。

        Args:
            format: ログの書式文字列(使わない)。
            *args: 書式に埋め込む値(使わない)。
        """


def main() -> None:
    """画面(8000)・提供者(8001)・第三者(8002)の 3 サーバをまとめて起動する。

    "--no-browser" を付けるとブラウザを開かない。止めるときは Ctrl+C。

    Raises:
        SystemExit: ポートを開けないとき。
    """
    try:
        ui = ThreadingHTTPServer(("127.0.0.1", UI_PORT), functools.partial(QuietStatic, directory=str(WEB_DIR)))
    except OSError as exc:
        sys.exit(f"ポート {UI_PORT} を開けません({exc})。ほかのプログラムが使っていないか確認してください。")
    servers = [ui, provider_server.make_server(), third_party_server.make_server()]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://localhost:{UI_PORT}/"
    print(f"画面        : {url}")
    print(f"提供者 API  : http://127.0.0.1:{provider_server.PORT}  (秘密鍵を持つ)")
    print(f"第三者 API  : http://127.0.0.1:{third_party_server.PORT}  (最初は鍵を持たない)")
    print("止めるときは Ctrl+C。\n", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\n終了します。")
        for s in servers:
            s.shutdown()


if __name__ == "__main__":
    main()
