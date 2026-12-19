"""提供者のサーバ。秘密鍵を持ち、文章の生成と、透かしの検出 API を提供する。"""
from __future__ import annotations

import os
from http.server import ThreadingHTTPServer
from typing import Any

import wm_core as wm
from _http import RouteHandler, serve

PORT = 8001
KEY = os.environ.get("WM_PROVIDER_KEY", "20261212")  # 提供者だけが知っている秘密鍵


def generate(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """透かしあり/なしの文章を生成する。

    Args:
        body: {"watermark": bool}(省略時は true)。

    Returns:
        (ステータス, {"text": 文章, "watermark": bool}, ログ用の一言)。
    """
    watermark = bool(body.get("watermark", True))
    tokens = wm.generate(wm.GRAMMAR_A, KEY if watermark else None)
    return 200, {"text": "".join(tokens), "watermark": watermark}, ("透かしあり" if watermark else "透かしなし") + f" {len(tokens)}語"


def detect(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """文章を提供者の秘密鍵で検査する。

    Args:
        body: {"text": 検査する文章}。

    Returns:
        (ステータス, 検出結果とトークン列, ログ用の一言)。

    Raises:
        KeyError: body に "text" がないとき。
    """
    d = wm.detect(body["text"], KEY)
    return 200, {**d.as_dict(), "tokens": wm.tokenize(body["text"])}, f"z={d.z:.2f} " + ("透かしあり" if d.watermarked else "なし")


def share_key(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """秘密鍵を第三者に渡す。

    第三者に検出を任せるには、秘密鍵そのものを渡すしかない。ここが問題の出発点。

    Args:
        body: 使わない。

    Returns:
        (ステータス, {"key": 秘密鍵}, ログ用の一言)。
    """
    return 200, {"key": KEY}, "秘密鍵を第三者に渡した"


def leak_key(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """秘密鍵の漏えいを模擬する(提供者の同意なしに鍵が外に出る)。

    設定ファイル・ログ・バックアップなどから秘密鍵が漏れた想定。
    /share-key とは仕組みが違うが、第三者の手に渡る鍵は同じもの。

    Args:
        body: 使わない。

    Returns:
        (ステータス, {"key": 秘密鍵}, ログ用の一言)。

    Examples:
        >>> status, payload, note = leak_key({})
        >>> status, note
        (200, '鍵が漏えいした(模擬)')
        >>> "key" in payload
        True
    """
    return 200, {"key": KEY}, "鍵が漏えいした(模擬)"


ROUTES: dict[str, RouteHandler] = {"/generate": generate, "/detect": detect, "/share-key": share_key, "/leak-key": leak_key}


def make_server() -> ThreadingHTTPServer:
    """提供者のサーバを作る。

    Returns:
        起動準備のできた HTTP サーバ。

    Raises:
        SystemExit: ポートを開けないとき。
    """
    return serve("提供者", PORT, ROUTES)


if __name__ == "__main__":
    print(f"提供者のサーバ: http://127.0.0.1:{PORT}")
    make_server().serve_forever()
