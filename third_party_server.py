"""第三者のサーバ。最初は鍵を持たない。鍵を受け取ると、検出も偽造もできるようになる。"""
from __future__ import annotations

import random
from http.server import ThreadingHTTPServer
from typing import Any

import wm_core as wm
from _http import RouteHandler, serve

PORT = 8002
state: dict[str, str | None] = {"key": None, "via": None}


def receive_key(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """秘密鍵とその入手経路を受け取って保存する。

    via は鍵の入手経路で、"shared"(提供者が渡した)か "stolen"(漏えいで盗んだ)。
    どちらでも手に入る鍵は同じで、その後にできることも同じ。

    Args:
        body: {"key": 秘密鍵, "via": "shared" | "stolen"}。via 省略時は "shared"。

    Returns:
        (ステータス, {"has_key": True, "via": 経路}, ログ用の一言)。

    Raises:
        KeyError: body に "key" がないとき。
        ValueError: via が "shared"/"stolen" 以外のとき。

    Examples:
        >>> receive_key({"key": "abc123", "via": "stolen"})
        (200, {'has_key': True, 'via': 'stolen'}, '鍵を受け取った(漏えいで盗んだ)')
        >>> forget_key({})
        (200, {'has_key': False}, '鍵を手放した')
    """
    via = body.get("via", "shared")
    if via not in ("shared", "stolen"):
        raise ValueError(f"via は shared か stolen で指定してください: {via!r}")
    state["key"] = str(body["key"])
    state["via"] = via
    return 200, {"has_key": True, "via": via}, "鍵を受け取った(" + ("漏えいで盗んだ" if via == "stolen" else "提供者から") + ")"


def forget_key(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """保存していた秘密鍵とその入手経路を手放す。

    Args:
        body: 使わない。

    Returns:
        (ステータス, {"has_key": False}, ログ用の一言)。

    Examples:
        >>> forget_key({})
        (200, {'has_key': False}, '鍵を手放した')
    """
    state["key"] = None
    state["via"] = None
    return 200, {"has_key": False}, "鍵を手放した"


def detect(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """受け取った鍵で文章を検査する。鍵がなければ 409。

    Args:
        body: {"text": 検査する文章}。

    Returns:
        (ステータス, 検出結果とトークン列 or エラー, ログ用の一言)。

    Raises:
        KeyError: body に "text" がないとき。
    """
    key = state["key"]
    if key is None:
        return 409, {"error": "no_key", "message": "鍵がないので検査できません"}, "鍵がない"
    d = wm.detect(body["text"], key)
    return 200, {**d.as_dict(), "tokens": wm.tokenize(body["text"])}, f"z={d.z:.2f} " + ("透かしあり" if d.watermarked else "なし")


def forge(body: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    """提供者のモデルを使わずに、自分のお知らせ文を「透かしあり」に見せかける。

    Args:
        body: {"guess": bool}。true、またはまだ鍵を持っていないときは当てずっぽうの鍵を使う。

    Returns:
        (ステータス, {"text": 偽造文, "used": 鍵の出所, "used_real_key": bool}, ログ用の一言)。
    """
    if body.get("guess") or state["key"] is None:
        key, how = str(random.randrange(10**7, 10**8)), "当てずっぽうの鍵"
    else:
        key, how = state["key"], "受け取った鍵"
    tokens = wm.generate(wm.GRAMMAR_B, key, mode="max")
    return 200, {"text": "".join(tokens), "used": how, "used_real_key": how == "受け取った鍵"}, f"偽造({how})"


ROUTES: dict[str, RouteHandler] = {"/receive-key": receive_key, "/forget-key": forget_key, "/detect": detect, "/forge": forge}


def make_server() -> ThreadingHTTPServer:
    """第三者のサーバを作る。

    Returns:
        起動準備のできた HTTP サーバ。

    Raises:
        SystemExit: ポートを開けないとき。
    """
    return serve("第三者", PORT, ROUTES)


if __name__ == "__main__":
    print(f"第三者のサーバ: http://127.0.0.1:{PORT}")
    make_server().serve_forever()
