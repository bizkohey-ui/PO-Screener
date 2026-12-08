#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
東証全銘柄 パーフェクトオーダー スクリーナー

  判定: 単純移動平均 5日 > 25日 > 75日（上昇パーフェクトオーダー）
  データ: 株価・指標 = Yahoo!ファイナンス（yfinance 経由・無料）
          銘柄一覧   = JPX「東証上場銘柄一覧」（無料）

1日1回実行すると data.js を作り直します。index.html を開くと結果が見られます。
  pip install yfinance pandas requests xlrd openpyxl
  python screener.py
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 設定
SHORT, MID, LONG = 5, 25, 75     # 移動平均の期間（日）
PERIOD = "2y"                     # 取得する株価の期間（経過日数は最大で約420営業日まで数えられる）
CHUNK = 200                       # 一度にまとめて取得する銘柄数
FUND_REFRESH_DAYS = 14            # PER・PBR等のもとになる1株データを取り直す間隔（日）
FUND_MAX_PER_RUN = 1500           # 1回の実行で取り直す最大銘柄数（Yahooへの負荷対策）
SPARK_DAYS = 60                   # ミニチャートに載せる日数
BREADTH_DAYS = 120                # 「PO銘柄数の推移」に載せる日数

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_JS = ROOT / "data.js"
JST = ZoneInfo("Asia/Tokyo")

JPX_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
JPX_FALLBACK = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
MARKETS = {"プライム": "P", "スタンダード": "S", "グロース": "G"}
FUND_FIELDS = ["trailingEps", "bookValue", "dividendRate", "trailingAnnualDividendRate",
               "sharesOutstanding", "impliedSharesOutstanding", "marketCap"]


def log(*a):
    print(datetime.now(JST).strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- 銘柄一覧
def parse_universe(df: pd.DataFrame) -> pd.DataFrame:
    """JPXの一覧から プライム/スタンダード/グロース の内国株式だけを取り出す"""
    df = df.rename(columns=lambda c: str(c).strip())
    seg = df["市場・商品区分"].astype(str)
    mk = seg.map(lambda s: next((v for k, v in MARKETS.items()
                                 if s.startswith(k) and "内国株式" in s), None))
    out = pd.DataFrame({
        "code": df["コード"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
        "name": df["銘柄名"].astype(str).str.strip(),
        "market": mk,
        "sector": df["33業種区分"].astype(str).str.strip(),
    })
    return out[out["market"].notna()].drop_duplicates("code").reset_index(drop=True)


def load_universe() -> pd.DataFrame:
    import requests
    cache_file = CACHE / "universe.csv"
    try:
        url = JPX_FALLBACK
        try:
            html = requests.get(JPX_PAGE, headers=UA, timeout=30).text
            m = re.search(r'href="([^"]+?data_j\.xlsx?)"', html)
            if m:
                url = requests.compat.urljoin(JPX_PAGE, m.group(1))
        except Exception as e:  # ページが読めなくても既知のURLで続行
            log("JPXのページを読めませんでした:", e)
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        uni = parse_universe(pd.read_excel(BytesIO(r.content), dtype=str))
        if len(uni) < 1000:
            raise ValueError(f"銘柄数が少なすぎます（{len(uni)}）")
        uni.to_csv(cache_file, index=False)
        return uni
    except Exception as e:
        if cache_file.exists():
            log("銘柄一覧の取得に失敗したので前回の一覧を使います:", e)
            return pd.read_csv(cache_file, dtype=str)
        raise


# ---------------------------------------------------------------- 株価
def _download(yf, tickers: list[str], tries: int = 3):
    for k in range(tries):
        try:
            df = yf.download(tickers, period=PERIOD, interval="1d", auto_adjust=True,
                             progress=False, threads=True, group_by="column")
            if df is not None and not df.empty:
                if not isinstance(df.columns, pd.MultiIndex):  # 1銘柄だけのとき
                    df.columns = pd.MultiIndex.from_product([df.columns, tickers])
                return df
        except Exception as e:
            log("  取得エラー:", type(e).__name__, e)
        time.sleep(15 * (k + 1))
    return None


def download_prices(codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """終値と出来高（行=日付, 列=証券コード）を返す"""
    import yfinance as yf
    tickers = [f"{c}.T" for c in codes]
    closes, vols = [], []

    def run(batch_list, size):
        missing = []
        for i in range(0, len(batch_list), size):
            part = batch_list[i:i + size]
            df = _download(yf, part)
            if df is None:
                missing += part
                continue
            c, v = df["Close"], df["Volume"]
            got = [t for t in part if t in c.columns and c[t].notna().any()]
            missing += [t for t in part if t not in got]
            closes.append(c[got])
            vols.append(v[got])
            log(f"  株価 {min(i + size, len(batch_list))}/{len(batch_list)}")
            time.sleep(2)
        return missing

    missing = run(tickers, CHUNK)
    if missing:
        log(f"取れなかった {len(missing)} 銘柄を取り直します")
        time.sleep(30)
        missing = run(missing, 50)
    log(f"株価が取れなかった銘柄: {len(missing)}")
    close = pd.concat(closes, axis=1)
    vol = pd.concat(vols, axis=1)
    close.columns = [t[:-2] for t in close.columns]
    vol.columns = [t[:-2] for t in vol.columns]
    close = close.loc[:, ~close.columns.duplicated()]
    vol = vol.loc[:, ~vol.columns.duplicated()]
    idx = pd.to_datetime(close.index)
    close.index = vol.index = idx.tz_localize(None) if idx.tz is not None else idx
    close = close.sort_index().dropna(how="all")
    return close, vol.reindex(close.index)


# ---------------------------------------------------------------- 判定
def screen(close: pd.DataFrame, vol: pd.DataFrame) -> dict:
    """パーフェクトオーダー判定と各種テクニカル値"""
    close = close.sort_index()
    n = len(close)
    # 直近5営業日以内に値がない銘柄（売買停止など）は対象外
    recent = close.iloc[-min(5, n):].notna().any()
    c = close.ffill(limit=5)
    s5 = c.rolling(SHORT, min_periods=SHORT).mean()
    s25 = c.rolling(MID, min_periods=MID).mean()
    s75 = c.rolling(LONG, min_periods=LONG).mean()
    po = ((s5 > s25) & (s25 > s75)).astype(int)            # NaNは0（=非該当）
    po.loc[:, ~recent] = 0
    run = po.iloc[::-1].cumprod().sum()                     # 最新日から遡って連続している日数
    measurable = s75.notna().sum()                           # 判定できた日数
    ended = (po.iloc[-2] == 1) & (po.iloc[-1] == 0) if n >= 2 else po.iloc[-1] * 0

    new = (po == 1) & (po.shift(1) == 0)
    breadth = pd.DataFrame({"po": po.sum(axis=1), "new": new.sum(axis=1)}).iloc[-BREADTH_DAYS:]
    breadth = breadth[s75.notna().any(axis=1).iloc[-BREADTH_DAYS:]]

    turnover = (c * vol.fillna(0)).iloc[-20:].mean() / 1e8  # 20日平均売買代金（億円）
    hi52 = c.iloc[-250:].max()

    def pct(a, b):
        return (a / b - 1) * 100

    out = {}
    for code in po.columns[po.iloc[-1] == 1]:
        k = int(run[code])
        p = float(c[code].iloc[-1])
        out[code] = {
            "days": k,
            "since": close.index[-k].strftime("%Y-%m-%d"),
            "capped": bool(k >= measurable[code]),
            "p": p,
            "d1": pct(p, c[code].iloc[-2]) if n >= 2 else None,
            "d20": pct(p, c[code].iloc[-21]) if n >= 21 else None,
            "k25": pct(p, s25[code].iloc[-1]),
            "up3": bool(s5[code].iloc[-1] > s5[code].iloc[-2] and s25[code].iloc[-1] > s25[code].iloc[-2]
                        and s75[code].iloc[-1] > s75[code].iloc[-2]),
            "s5": float(s5[code].iloc[-1]), "s25": float(s25[code].iloc[-1]), "s75": float(s75[code].iloc[-1]),
            "tv": float(turnover[code]),
            "hi": pct(p, hi52[code]),
            "spark": spark(c[code], s25[code], s75[code]),
        }
    return {
        "date": close.index[-1].strftime("%Y-%m-%d"),
        "priced": int(recent.sum()),
        "ended": int(ended.sum()),
        "rows": out,
        "breadth": [[d.strftime("%Y-%m-%d"), int(r.po), int(r.new)] for d, r in breadth.iterrows()],
    }


def spark(*series) -> str:
    """直近SPARK_DAYS日の 終値/25日線/75日線 を 00〜99 の2桁ずつに詰める（欠損は--）"""
    tail = [s.iloc[-SPARK_DAYS:] for s in series]
    vals = pd.concat(tail)
    lo, hi = vals.min(), vals.max()
    span = (hi - lo) or 1
    enc = []
    for s in tail:
        enc.append("".join("--" if pd.isna(x) else f"{int(round((x - lo) / span * 99)):02d}" for x in s))
    return "|".join(enc)


# ---------------------------------------------------------------- 1株データ（PER/PBR/利回り/時価総額のもと）
def _num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def update_fundamentals(codes: list[str], today: str) -> dict:
    """1株利益・1株純資産・1株配当・発行済株式数をYahooから取り、cache/fundamentals.json に貯める。
    PER等は毎日の終値で計算し直すので、この元データは FUND_REFRESH_DAYS 日ごとの取り直しで十分。"""
    import yfinance as yf
    path = CACHE / "fundamentals.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    t = date.fromisoformat(today)

    def age(code):
        e = cache.get(code)
        return 10 ** 6 if not e else (t - date.fromisoformat(e["at"])).days

    todo = sorted([c for c in codes if age(c) >= FUND_REFRESH_DAYS], key=age, reverse=True)[:FUND_MAX_PER_RUN]
    log(f"指標データ: 取得対象 {len(todo)} 銘柄（キャッシュ {len(cache)} 銘柄）")
    fails = 0
    for i, code in enumerate(todo, 1):
        try:
            info = yf.Ticker(f"{code}.T").info or {}
            # 指標が載っていない銘柄も「取得済み」として記録し、次の取り直し時期まで待つ
            cache[code] = {k: _num(info.get(k)) for k in FUND_FIELDS} | {"at": today}
            fails = 0
        except Exception as e:
            fails += 1
            msg = f"{type(e).__name__} {e}"
            if "Rate" in msg or "Too Many" in msg or "429" in msg:
                log("  アクセス制限にかかったので60秒待ちます")
                time.sleep(60)
            if fails >= 20:
                log("  失敗が続いたので今回の指標取得はここまでにします（次回続きから）")
                break
        if i % 100 == 0:
            _save_json(path, cache)
            log(f"  指標 {i}/{len(todo)}")
        time.sleep(0.4)
    _save_json(path, cache)
    return cache


def _save_json(path: Path, obj: dict):
    # 1銘柄1行にしておくと、毎日の保存で履歴がふくらみにくい
    lines = [f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(v, ensure_ascii=False, sort_keys=True)}"
             for k, v in sorted(obj.items())]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def ratios(f: dict | None, price: float) -> dict:
    """キャッシュした1株データと最新終値から PER/PBR/配当利回り/時価総額/ROE を出す"""
    if not f:
        return {"per": None, "pbr": None, "dy": None, "mc": None, "roe": None}
    eps, bps = f.get("trailingEps"), f.get("bookValue")
    dps = f.get("dividendRate")
    if dps is None:
        dps = f.get("trailingAnnualDividendRate")
    shares = f.get("sharesOutstanding") or f.get("impliedSharesOutstanding")
    per = price / eps if eps and eps > 0 else None
    pbr = price / bps if bps and bps > 0 else None
    dy = dps / price * 100 if dps is not None and dps >= 0 else None
    if shares:
        mc = shares * price / 1e8
    elif f.get("marketCap"):
        mc = f["marketCap"] / 1e8
    else:
        mc = None
    roe = eps / bps * 100 if eps is not None and bps and bps > 0 else None
    # 明らかな異常値は捨てる
    if per is not None and per > 2000: per = None
    if pbr is not None and pbr > 200: pbr = None
    if dy is not None and dy > 25: dy = None
    if roe is not None and abs(roe) > 300: roe = None
    return {"per": per, "pbr": pbr, "dy": dy, "mc": mc, "roe": roe}


# ---------------------------------------------------------------- 出力
def r2(x, nd=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def build_payload(res: dict, uni: pd.DataFrame, fund: dict, universe_n: int, demo: bool = False) -> dict:
    meta_u = uni.set_index("code")
    rows = []
    for code, r in res["rows"].items():
        if code not in meta_u.index:
            continue
        u = meta_u.loc[code]
        q = ratios(fund.get(code), r["p"])
        rows.append({
            "c": code, "n": u["name"], "m": u["market"], "s": u["sector"],
            "p": r2(r["p"], 1), "d1": r2(r["d1"]), "d20": r2(r["d20"], 1),
            "days": r["days"], "since": r["since"], "cap": r["capped"], "up3": r["up3"],
            "k25": r2(r["k25"]), "s5": r2(r["s5"], 1), "s25": r2(r["s25"], 1), "s75": r2(r["s75"], 1),
            "tv": r2(r["tv"]), "hi": r2(r["hi"], 1),
            "mc": r2(q["mc"], 0), "per": r2(q["per"], 1), "pbr": r2(q["pbr"]),
            "dy": r2(q["dy"]), "roe": r2(q["roe"], 1),
            "sp": r["spark"],
        })
    rows.sort(key=lambda x: (x["days"], -(x["tv"] or 0)))
    return {
        "meta": {
            "generated_at": datetime.now(JST).strftime("%Y-%m-%d %H:%M"),
            "market_date": res["date"],
            "universe": universe_n,
            "priced": res["priced"],
            "po_count": len(rows),
            "new_today": sum(1 for x in rows if x["days"] == 1),
            "ended_today": res["ended"],
            "sma": [SHORT, MID, LONG],
            "spark_days": SPARK_DAYS,
            "demo": demo,
        },
        "breadth": res["breadth"],
        "rows": rows,
    }


def write_js(payload: dict, path: Path | None = None):
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    (path or OUT_JS).write_text("window.PO_DATA = " + text + ";\n", encoding="utf-8")


def main():
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    today = datetime.now(JST).date().isoformat()
    uni = load_universe()
    log(f"対象銘柄: {len(uni)}（プライム/スタンダード/グロース）")
    close, vol = download_prices(uni["code"].tolist())
    log(f"株価取得: {close.shape[1]} 銘柄 × {close.shape[0]} 日（最新 {close.index[-1].date()}）")
    res = screen(close, vol)
    log(f"パーフェクトオーダー: {len(res['rows'])} 銘柄")
    fund = update_fundamentals(list(res["rows"].keys()), today)
    payload = build_payload(res, uni, fund, len(uni))
    write_js(payload)
    m = payload["meta"]
    log(f"完了: PO {m['po_count']} 銘柄 / 本日発生 {m['new_today']} / 本日崩れ {m['ended_today']}"
        f"（{(time.time() - t0) / 60:.1f} 分）")


if __name__ == "__main__":
    sys.exit(main())
