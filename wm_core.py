"""テキスト透かしの学習用コア(模擬モデル + SynthID-Text 方式の簡略な再現)。

- 模擬モデル: 文の区切りごとに 3〜4 個の言い回しから 1 つを選ぶ、穴埋め式の文章生成器。
- 埋め込み: トーナメントサンプリング。候補を 2**layers 個引き、層ごとに g 値の大きいほうを勝ち残らせる。
- 検出: 各語の g 値(鍵・層・直前の文脈・語から決まる 0/1)の平均が 0.5 より有意に大きいかを z 検定する。
- 偽造: 鍵を知っていれば、g 値の合計が最大の言い回しを選ぶだけでよい。

実在のサービスの鍵や検出器とは無関係で、標準ライブラリだけで動く。
"""
from __future__ import annotations

import hashlib
import hmac
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

LAYERS = 4       # トーナメントの層の数(g 関数の数)
CTX_LEN = 3      # g 値の計算に使う直前の語の数
THRESHOLD = 4.0  # z がこれ以上なら「透かしあり」

Slot = list[str]             # 1 つの位置で選べる言い回しの候補
Sentence = list[Slot]        # 1 文(候補の並び)
Grammar = list[Sentence]     # 文の並びとして書かれた文法

_T = TypeVar("_T")


class RandomSource(Protocol):
    """乱数源。既定値の random モジュールそのものと random.Random の両方を想定する。"""

    def choice(self, seq: Sequence[_T]) -> _T:
        """seq の中から 1 つを無作為に返す。

        Args:
            seq: 空でない候補の列。

        Returns:
            選ばれた 1 要素。

        Examples:
            random.Random はこの Protocol を満たす乱数源として使える。
            シードを固定すれば、結果は毎回同じになる。

            >>> import random
            >>> random.Random(0).choice(["a", "b"])
            'b'
        """
        ...

    def random(self) -> float:
        """0.0 以上 1.0 未満の一様乱数を返す。

        Returns:
            [0.0, 1.0) の乱数。

        Examples:
            同じく random.Random が使え、値は 0.0 以上 1.0 未満。

            >>> import random
            >>> round(random.Random(0).random(), 4)
            0.8444
        """
        ...


# 文字列は固定の語、リストは言い回しの候補。固定の語は直前の候補に連結して 1 語として扱う。
GRAMMAR_A_RAW: list[list[str | list[str]]] = [
    [["今朝は", "けさは", "今日の朝は"], ["少し", "やや", "いくらか", "ほんのり"], ["冷たい", "涼しい", "ひんやりした", "澄んだ"], "風が", ["吹いて", "流れて", "通り抜けて"], "いた。"],
    [["駅まで", "川沿いを", "公園まで", "商店街を"], ["ゆっくり", "のんびり", "足早に", "ぶらぶら"], ["歩く", "散歩する", "進む"], "と、", ["木々", "並木", "街路樹", "庭先の木"], "が", ["色づき", "紅葉し", "葉を落とし"], "はじめていた。"],
    [["空", "東の空", "頭上"], "は", ["高く", "青く", "明るく", "淡く"], "、", ["雲", "薄い雲", "綿のような雲"], "が", ["ゆっくり", "静かに", "のんびり"], ["流れて", "動いて", "広がって"], "いる。"],
    [["通りの", "角の", "駅前の", "いつもの"], ["パン屋", "喫茶店", "八百屋", "花屋"], "からは", ["いい", "香ばしい", "甘い", "懐かしい"], ["匂い", "香り"], "が", ["漂って", "届いて", "流れて"], "きた。"],
    [["店先", "窓辺", "軒先", "入口"], "には", ["小さな", "古い", "丸い", "木の"], ["椅子", "看板", "鉢植え", "黒板"], "が", ["置かれ", "並び", "出され"], "、", ["猫", "小鳥", "子ども", "常連客"], "が", ["のんびり", "静かに", "じっと"], ["座って", "休んで", "待って"], "いた。"],
    [["こういう", "こんな", "そういう"], ["朝", "時間", "ひととき"], "は", ["なんだか", "どこか", "不思議と", "妙に"], ["落ち着く", "ほっとする", "心地よい", "うれしい"], "。"],
    [["帰り道", "その後", "昼前に", "午後に"], ["本屋", "図書館", "市場", "文具店"], "に", ["寄って", "立ち寄って", "足を運んで"], "、", ["一冊", "二冊", "数冊", "何冊か"], ["選んだ", "買った", "借りた", "手に取った"], "。"],
    [["表紙", "題名", "帯の言葉", "挿絵"], "が", ["気に入った", "目を引いた", "印象に残った"], "ので、", ["迷わず", "すぐに", "思い切って", "つい"], ["決めた", "手に入れた", "持ち帰った"], "。"],
    [["家に", "部屋に", "自宅に"], ["戻る", "帰る", "着く"], "と", ["お茶", "コーヒー", "紅茶", "白湯"], "を", ["いれて", "用意して", "沸かして"], "、", ["窓際", "ソファ", "机", "縁側"], "で", ["読み", "めくり", "眺め"], "はじめた。"],
    [["最初の", "冒頭の", "はじめの"], ["数ページ", "一章", "場面"], "から", ["引き込まれ", "夢中になり", "目が離せず"], "、", ["気づけば", "いつの間にか", "あっという間に"], ["夕方", "日暮れ", "夜", "薄暗い時間"], "になっていた。"],
    [["外", "窓の外", "庭", "ベランダ"], "では", ["虫", "鳥", "風", "遠くの電車"], "の", ["声", "音", "気配"], "が", ["かすかに", "静かに", "ときどき", "遠く"], ["聞こえる", "響く", "届く"], "。"],
    [["明日", "週末", "来週", "次の休み"], "も", ["晴れたら", "時間があれば", "早く起きられたら"], ["同じ道", "別の道", "少し遠く", "隣町"], "を", ["歩いて", "訪ねて", "巡って"], "みたい。"],
    [["季節", "景色", "町の様子", "空の色"], "は", ["少しずつ", "ゆっくり", "確実に", "静かに"], ["変わって", "移ろって", "進んで"], "いく。"],
    [["その", "そんな", "小さな"], ["変化", "違い", "移り変わり"], "に", ["気づける", "目を向けられる", "立ち止まれる"], ["自分", "暮らし", "毎日", "余裕"], "で", ["いたい", "ありたい", "過ごしたい"], "と思う。"],
    [["夜", "晩", "寝る前"], "は", ["簡単な", "温かい", "軽い", "質素な"], ["食事", "夕食", "スープ", "鍋"], "を", ["作って", "用意して", "こしらえて"], "、", ["早めに", "ゆっくり", "静かに"], ["済ませた", "食べた", "味わった"], "。"],
    [["食後", "片付けのあと", "そのあと"], "に", ["日記", "手帳", "ノート", "メモ"], "を", ["開いて", "取り出して", "広げて"], "、", ["今日の", "一日の", "朝からの"], ["出来事", "気づき", "景色", "発見"], "を", ["書き留めた", "記した", "まとめた"], "。"],
    [["書いて", "文字にして", "振り返って"], "みると、", ["何気ない", "ささやかな", "普段の", "見慣れた"], ["時間", "風景", "出来事"], "にも", ["意味", "味わい", "発見", "楽しさ"], "があると", ["わかる", "感じる", "気づく"], "。"],
    [["忙しい", "慌ただしい", "せわしない"], ["日", "毎日", "週"], "ほど、", ["こうした", "そうした", "この種の"], ["習慣", "時間", "ひと手間"], "を", ["大事に", "大切に", "丁寧に"], ["したい", "守りたい", "続けたい"], "。"],
    [["明かり", "電気", "ランプ", "灯り"], "を", ["消して", "落として", "暗くして"], ["布団", "寝床", "ベッド"], "に", ["入る", "もぐる", "横になる"], "と、", ["すぐに", "ほどなく", "いつの間にか"], ["眠く", "まぶたが重く", "うとうと"], "なった。"],
    [["今日", "この一日", "きょうという日"], "は", ["良い", "穏やかな", "静かな", "満ち足りた"], ["一日", "日", "休日"], "だった。"],
]

GRAMMAR_B_RAW: list[list[str | list[str]]] = [
    [["今週", "来週", "今度の"], ["土曜", "日曜", "祝日"], "の", ["朝", "午前", "早朝"], "、", ["町内", "地域", "近所", "自治会"], "の", ["清掃", "草取り", "落ち葉集め", "花壇の手入れ"], "を", ["行います", "実施します", "予定しています"], "。"],
    [["集合", "待ち合わせ", "受付"], "は", ["公民館", "公園の入口", "集会所", "神社の前"], "で、", ["九時", "八時半", "十時"], "に", ["始めます", "開始します", "スタートします"], "。"],
    [["軍手", "手袋", "タオル", "飲み物"], "と", ["帽子", "ほうき", "ちりとり", "ごみ袋"], "は", ["各自で", "できれば", "可能な方は"], ["ご用意", "ご持参", "お持ち"], "ください。"],
    [["雨", "悪天候", "荒天", "強風"], "の", ["場合", "とき", "際"], "は", ["翌週", "次の日曜", "来月"], "に", ["延期", "順延", "変更"], "します。"],
    [["当日", "その日", "作業中"], "は", ["動きやすい", "汚れてもよい", "暖かい"], ["服装", "靴", "格好"], "で", ["お越し", "お集まり", "ご参加"], "ください。"],
    [["集めた", "拾った", "まとめた"], ["落ち葉", "ごみ", "枝"], "は", ["堆肥置き場", "所定の場所", "回収所"], "に", ["運びます", "まとめます", "出します"], "。"],
    [["小さな", "短い", "少しの"], ["時間", "作業", "手伝い"], "でも", ["大歓迎", "十分", "ありがたい"], "です。"],
    [["終了後", "作業のあと", "最後に"], "、", ["お茶", "お菓子", "軽食", "温かい飲み物"], "を", ["用意して", "配って", "お出しして"], "いますので、", ["ぜひ", "どうぞ", "気軽に"], ["ご参加", "お立ち寄り", "お越し"], "ください。"],
    [["ご不明な点", "質問", "ご相談", "連絡事項"], "は", ["役員", "班長", "事務局", "担当"], "まで", ["お知らせ", "ご連絡", "お問い合わせ"], "ください。"],
    [["皆さま", "ご近所の方", "ご家族", "お子さま"], "の", ["ご協力", "ご参加", "お手伝い"], "を", ["お待ちして", "楽しみにして", "お願いして"], "います。"],
    [["参加", "出欠", "人数"], "は", ["事前に", "前日までに", "当日でも"], ["回覧板", "掲示板", "電話", "メール"], "で", ["お伝え", "ご連絡", "お知らせ"], "ください。"],
    [["道具", "用具", "掃除道具"], "が", ["足りない", "ない", "不足する"], ["場合", "とき", "方"], "は", ["貸し出し", "共用", "予備"], "も", ["あります", "ございます", "用意します"], "。"],
    [["短時間", "途中から", "少しだけ"], "の", ["参加", "お手伝い", "顔出し"], "も", ["歓迎", "大丈夫", "可能"], "です。"],
]


def _merge(grammar: list[list[str | list[str]]]) -> Grammar:
    """生の文法を、候補のリストだけの文法にまとめる。

    固定の語(文字列)は、直前の候補の各言い回しに連結して 1 語にする。

    Args:
        grammar: 文ごとに、候補のリストと固定の語の文字列が混ざった文法。

    Returns:
        各文が候補のリストだけで表された文法。

    Examples:
        固定の語 "風が" と "。" は、直前の候補の各言い回しに連結される。

        >>> _merge([[["今朝は", "けさは"], "風が", ["吹いた", "流れた"], "。"]])
        [[['今朝は風が', 'けさは風が'], ['吹いた。', '流れた。']]]
    """
    out: Grammar = []
    for sent in grammar:
        slots: Sentence = []
        for slot in sent:
            if isinstance(slot, list):
                slots.append(list(slot))
            else:
                slots[-1] = [c + slot for c in slots[-1]]
        out.append(slots)
    return out


GRAMMAR_A: Grammar = _merge(GRAMMAR_A_RAW)  # 提供者のモデルが書く随筆
GRAMMAR_B: Grammar = _merge(GRAMMAR_B_RAW)  # 第三者が書きたいお知らせ
VOCAB: list[str] = sorted({c for g in (GRAMMAR_A, GRAMMAR_B) for s in g for slot in s for c in slot}, key=len, reverse=True)


def g_value(key: str, layer: int, context: tuple[str, ...], token: str) -> int:
    """鍵付きの擬似乱数ビット。鍵を知らなければ 0/1 は予測できない。

    Args:
        key: 秘密鍵。
        layer: g 関数の層番号。
        context: 直前の語の列。
        token: 対象の語。

    Returns:
        0 か 1。同じ入力には必ず同じ値を返す。

    Examples:
        文脈 ("<s>",) における、3 候補の層ごとのビット。

        >>> ctx = ("<s>",)
        >>> [g_value("20261212", l, ctx, "きれい") for l in range(4)]
        [0, 1, 1, 0]
        >>> [g_value("20261212", l, ctx, "美しい") for l in range(4)]
        [1, 0, 1, 0]
        >>> [g_value("20261212", l, ctx, "見事") for l in range(4)]
        [1, 0, 1, 1]

        同じ呼び出しは必ず同じ結果。違う鍵では別のビット列になりうる。

        >>> g_value("20261212", 0, ctx, "きれい") == g_value("20261212", 0, ctx, "きれい")
        True
        >>> g_value("12345", 0, ctx, "きれい")
        0
    """
    msg = "\x01".join([str(layer), "\x02".join(context), token]).encode()
    return hmac.new(str(key).encode(), msg, hashlib.sha256).digest()[0] & 1


def _ctx(history: list[str], ctx_len: int) -> tuple[str, ...]:
    """文脈として使う直前 ctx_len 個の語を取り出す。

    Args:
        history: これまでに生成した語の列。
        ctx_len: 文脈に使う直前の語の数。

    Returns:
        直前の語のタプル。文の頭では短くなる。

    Examples:
        履歴の末尾から ctx_len 個を取る。文の頭では履歴が短いまま。

        >>> _ctx(["<s>", "今朝は", "少し", "冷たい"], 3)
        ('今朝は', '少し', '冷たい')
        >>> _ctx(["<s>"], 3)
        ('<s>',)
    """
    return tuple(history[-ctx_len:])


def tournament(cands: Slot, key: str, context: tuple[str, ...], layers: int = LAYERS, rng: RandomSource = random) -> str:
    """SynthID-Text 方式: 元の分布から候補を引き、層ごとに g 値で勝ち抜き戦をする。

    Args:
        cands: この位置で選べる言い回しの候補。
        key: 秘密鍵。
        context: 直前の語の列。
        layers: トーナメントの層の数。候補を 2**layers 個引く。
        rng: 乱数源。既定は random モジュールそのもの。

    Returns:
        トーナメントを勝ち抜いた 1 語。

    Examples:
        候補ごとの g 値の合計と、トーナメントの勝者。
        必ずしも合計最大の候補が勝つとは限らない(引きは確率的)。

        >>> import random
        >>> cands = ["きれい", "美しい", "見事"]
        >>> [(c, sum(g_value("20261212", l, ("<s>",), c) for l in range(4))) for c in cands]
        [('きれい', 2), ('美しい', 2), ('見事', 3)]
        >>> tournament(cands, "20261212", ("<s>",), rng=random.Random(0))
        '美しい'
    """
    pool = [rng.choice(cands) for _ in range(2 ** layers)]
    for layer in range(layers):
        nxt: list[str] = []
        for a, b in zip(pool[0::2], pool[1::2]):
            ga, gb = g_value(key, layer, context, a), g_value(key, layer, context, b)
            nxt.append(a if ga > gb else b if gb > ga else rng.choice((a, b)))
        pool = nxt
    return pool[0]


def best_of(cands: Slot, key: str, context: tuple[str, ...], layers: int = LAYERS, rng: RandomSource = random) -> str:
    """偽造用: g 値の合計が最大の候補を選ぶ(鍵を知っている人だけができる)。

    Args:
        cands: この位置で選べる言い回しの候補。
        key: 秘密鍵。
        context: 直前の語の列。
        layers: g 関数の層の数。
        rng: 乱数源。

    Returns:
        g 値の合計が最大だった候補。同点ならその中から 1 つ。

    Examples:
        g 値の合計が最大の候補(ここでは 見事 = 3)が返る。

        >>> import random
        >>> cands = ["きれい", "美しい", "見事"]
        >>> [(c, sum(g_value("20261212", l, ("<s>",), c) for l in range(4))) for c in cands]
        [('きれい', 2), ('美しい', 2), ('見事', 3)]
        >>> best_of(cands, "20261212", ("<s>",), rng=random.Random(0))
        '見事'
    """
    scored = [(sum(g_value(key, l, context, c) for l in range(layers)), c) for c in cands]
    top = max(s for s, _ in scored)
    return rng.choice([c for s, c in scored if s == top])


def generate(grammar: Grammar, key: str | None = None, mode: str = "tournament",
             layers: int = LAYERS, ctx_len: int = CTX_LEN, rng: RandomSource = random) -> list[str]:
    """文章(語のリスト)を生成する。key=None なら透かしなし。mode は "tournament" か "max"。

    Args:
        grammar: 生成に使う文法。
        key: 秘密鍵。None なら透かしを埋め込まない。
        mode: "tournament" は透かし入りの生成、"max" は g 値を最大化する偽造用。
        layers: g 関数の層の数。
        ctx_len: 文脈に使う直前の語の数。
        rng: 乱数源。

    Returns:
        生成された語のリスト。

    Examples:
        鍵付き生成(透かし入り)・鍵なし生成・mode="max"(偽造)のそれぞれの冒頭。
        鍵なしはただの無作為抽出なので透かしは入らない。

        >>> import random
        >>> wm = generate(GRAMMAR_A, "20261212", rng=random.Random(0))
        >>> len(wm)
        99
        >>> "".join(wm[:3])
        '今日の朝はほんのりひんやりした風が'
        >>> "".join(generate(GRAMMAR_A, rng=random.Random(0))[:3])
        'けさはほんのり冷たい風が'
        >>> "".join(generate(GRAMMAR_B, "20261212", mode="max", rng=random.Random(0))[:3])
        '来週土曜の午前、'
    """
    tokens: list[str] = []
    history: list[str] = ["<s>"]
    for sent in grammar:
        for cands in sent:
            context = _ctx(history, ctx_len)
            if key is None:
                tok = rng.choice(cands)
            elif mode == "max":
                tok = best_of(cands, key, context, layers, rng)
            else:
                tok = tournament(cands, key, context, layers, rng)
            tokens.append(tok)
            history.append(tok)
    return tokens


def tokenize(text: str) -> list[str]:
    """既知の言い回しに最長一致で区切る。未知の文字は 1 文字ずつの語になる。

    Args:
        text: 区切りたい文章。空白類は先に取り除く。

    Returns:
        語のリスト。

    Examples:
        既知の言い回しは最長一致で 1 語に。空白は除かれ、未知の文字は 1 文字の語。

        >>> tokenize("今朝は少し冷たい風が吹いていた。?")
        ['今朝は', '少し', '冷たい風が', '吹いていた。', '?']
        >>> tokenize("駅まで  ゆっくり  歩くと、")
        ['駅まで', 'ゆっくり', '歩くと、']
    """
    tokens: list[str] = []
    i = 0
    text = "".join(text.split())
    while i < len(text):
        for v in VOCAB:
            if text.startswith(v, i):
                tokens.append(v)
                i += len(v)
                break
        else:
            tokens.append(text[i])
            i += 1
    return tokens


@dataclass
class Detection:
    """透かしの検出結果。

    Attributes:
        z: 検出スコア。
        mean: g 値の平均(偶然なら 0.5)。
        n_tokens: 採点した語の数。
        per_token: 語ごとの g 値の平均(重複して採点しなかった語は None)。
        watermarked: z >= THRESHOLD。
    """
    z: float                    # 検出スコア
    mean: float                 # g 値の平均(偶然なら 0.5)
    n_tokens: int               # 採点した語の数
    per_token: list[float | None]  # 語ごとの g 値の平均(重複して採点しなかった語は None)
    watermarked: bool           # z >= THRESHOLD

    def as_dict(self) -> dict[str, Any]:
        """JSON で返せる形にする。

        Returns:
            各フィールドを同名のキーに持つ辞書。

        Examples:
            小さな検出結果を JSON で返せる辞書にする。

            >>> Detection(4.5, 0.7, 10, [0.75, None], True).as_dict()
            {'z': 4.5, 'mean': 0.7, 'n_tokens': 10, 'per_token': [0.75, None], 'watermarked': True}
        """
        return {"z": self.z, "mean": self.mean, "n_tokens": self.n_tokens,
                "per_token": self.per_token, "watermarked": self.watermarked}


def detect(tokens: list[str] | str, key: str, layers: int = LAYERS,
           ctx_len: int = CTX_LEN, threshold: float = THRESHOLD) -> Detection:
    """語のリスト(または文字列)を鍵で検査する。

    各語の全層の g 値を集め、平均が 0.5 より大きいかを z 検定する。
    同じ(文脈, 語)の組は 1 回だけ数える。

    Args:
        tokens: 検査する語のリスト。文字列なら tokenize() で先に区切る。
        key: 秘密鍵。
        layers: g 関数の層の数。
        ctx_len: 文脈に使う直前の語の数。
        threshold: 「透かしあり」と判定する z のしきい値。

    Returns:
        検出結果。

    Examples:
        透かし入りの文章は z が高く「あり」になる。違う鍵や透かしなしでは低い。

        >>> import random
        >>> wm = generate(GRAMMAR_A, "20261212", rng=random.Random(0))
        >>> d = detect(wm, "20261212")
        >>> d.watermarked, round(d.z, 2), d.n_tokens
        (True, 7.64, 99)
        >>> d.per_token[:3]
        [0.75, 0.75, 0.25]

        文字列を渡しても先に tokenize されるので、同じ結果になる。

        >>> round(detect("".join(wm), "20261212").z, 2)
        7.64
        >>> round(detect(wm, "12345").z, 2)
        -0.2
        >>> round(detect(generate(GRAMMAR_A, rng=random.Random(0)), "20261212").z, 2)
        -0.8
    """
    if isinstance(tokens, str):
        tokens = tokenize(tokens)
    total: int = 0
    n: int = 0
    seen: set[tuple[tuple[str, ...], str]] = set()
    per: list[float | None] = []
    history: list[str] = ["<s>"]
    for tok in tokens:
        context = _ctx(history, ctx_len)
        if (context, tok) in seen:          # 同じ文脈と語の組は 1 回だけ数える
            per.append(None)
        else:
            seen.add((context, tok))
            g = sum(g_value(key, l, context, tok) for l in range(layers))
            per.append(g / layers)
            total += g
            n += layers
        history.append(tok)
    mean = total / n if n else 0.5
    z = (mean - 0.5) / (0.5 / math.sqrt(n)) if n else 0.0
    return Detection(z, mean, n // layers, per, z >= threshold)


def edit(tokens: list[str], rate: float, grammar: Grammar, rng: RandomSource = random) -> list[str]:
    """編集の模擬: 各語を確率 rate で、同じ位置の別の言い回しに置き換える。

    Args:
        tokens: 元の語のリスト。
        rate: 各語を置き換える確率(0.0〜1.0)。
        grammar: 置き換え候補を引く文法。
        rng: 乱数源。

    Returns:
        置き換え後の語のリスト。

    Examples:
        rate=0.0 なら何も変わらない。rate=1.0 なら代替がある語はすべて置き換わる。

        >>> import random
        >>> wm = generate(GRAMMAR_A, "20261212", rng=random.Random(0))
        >>> edit(wm, 0.0, GRAMMAR_A, rng=random.Random(0)) == wm
        True
        >>> e = edit(wm, 1.0, GRAMMAR_A, rng=random.Random(0))
        >>> sum(a != b for a, b in zip(wm, e)), len(wm)
        (99, 99)
    """
    slots = [c for s in grammar for c in s]
    out: list[str] = []
    for tok, cands in zip(tokens, slots):
        others = [c for c in cands if c != tok]
        out.append(rng.choice(others) if others and rng.random() < rate else tok)
    return out


if __name__ == "__main__":
    KEY = "20261212"
    wm = generate(GRAMMAR_A, KEY)
    print("".join(wm))
    print("正しい鍵 :", round(detect(wm, KEY).z, 2))
    print("違う鍵   :", round(detect(wm, "12345").z, 2))
    print("透かしなし:", round(detect(generate(GRAMMAR_A), KEY).z, 2))
    print("偽造     :", round(detect(generate(GRAMMAR_B, KEY, mode="max"), KEY).z, 2))
