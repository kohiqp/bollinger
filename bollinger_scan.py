# -*- coding: utf-8 -*-
"""PayPay証券の日本株・米国株を全件スキャンし、直近2取引日の±2σ超えを抽出。
SpyderでF5実行。CSVはこのファイルと同じフォルダに配置してください。
"""
from pathlib import Path
from datetime import datetime
import json
import pandas as pd
import yfinance as yf

# =========================================================
# 基本設定
# =========================================================
# __file__ を基準にすることでSpyderの作業フォルダ設定に左右されません。
BASE = Path(__file__).resolve().parent
PUBLIC = BASE / "public"
PUBLIC.mkdir(exist_ok=True)

BB_PERIOD = 25       # ボリンジャーバンドの移動平均期間（25取引日）
CHECK_DAYS = 2       # 直近2取引日を判定（土日・休場日は除外）
TEST_LIMIT = None    # Noneなら全銘柄。試験時は5などの数値に変更
CSV_FILES = {
    "japan": "paypay_japan_stocks_ticker.csv",
    "us": "paypay_us_stocks_ticker.csv",
}


def write_json(filename, data):
    """一時ファイルに書いてから置き換え、途中のJSONを公開しない。"""
    dest = PUBLIC / filename
    temp = PUBLIC / (filename + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(dest)


def scan_market(market, filename):
    """1市場をスキャンし、抽出結果・グラフ用データ・実行状況を返す。"""
    path = BASE / filename
    if not path.exists():
        print(f"CSVがありません: {path}")
        return [], {}, {"market": market, "status": "missing_csv", "scanned": 0, "failed": 0}

    # CSVには ticker と brand の2列が必要です。
    # ティッカーは数値ではなく文字列として読み込みます。
    master = pd.read_csv(path, dtype={"ticker": str})
    if not {"ticker", "brand"}.issubset(master.columns):
        raise ValueError(f"{filename} に ticker,brand 列が必要です")
    master = master.dropna(subset=["ticker"]).copy()
    master["ticker"] = master["ticker"].str.strip()
    master = master[master["ticker"] != ""].drop_duplicates("ticker")
    if TEST_LIMIT is not None:
        master = master.head(TEST_LIMIT)

    results, charts, errors = [], {}, []
    for n, row in enumerate(master.itertuples(index=False), 1):
        code = str(row.ticker)
        brand = str(row.brand) if pd.notna(row.brand) else code
        try:
            # 過去6か月の終値を取得します。銘柄ごとに通信するため全件では時間がかかります。
            df = yf.download(code, period="6mo", progress=False,
                             auto_adjust=False, threads=False)
            # yfinanceの列名が2階層の場合は価格項目の階層だけ残します。
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty or "Close" not in df or len(df) < BB_PERIOD:
                raise ValueError("株価データ不足")

            close = pd.to_numeric(df["Close"], errors="coerce")
            # MA25と標準偏差を計算し、上下の2σラインを求めます。
            middle = close.rolling(BB_PERIOD).mean()
            std = close.rolling(BB_PERIOD).std()
            upper = middle + 2 * std
            lower = middle - 2 * std

            # HTMLで銘柄別グラフを描くためのデータを保存します。
            # 欠損値はJSONで扱えるnullに変換します。
            points = []
            for date, c, m, u, l in zip(df.index, close, middle, upper, lower):
                def val(x):
                    return None if pd.isna(x) else round(float(x), 4)
                points.append({"date": date.strftime("%Y-%m-%d"),
                               "close": val(c), "middle": val(m),
                               "upper": val(u), "lower": val(l)})
            charts[code] = {"brand": brand, "points": points[-90:]}

            # 最新2取引日を判定します。
            # σ値 = (終値 - MA25) / 標準偏差。絶対値が2を超えたら抽出します。
            for date in df.index[-CHECK_DAYS:]:
                c, m, s = close.loc[date], middle.loc[date], std.loc[date]
                if pd.isna(c) or pd.isna(m) or pd.isna(s) or s <= 0:
                    continue
                sigma = float((c - m) / s)
                if abs(sigma) > 2:
                    results.append({"market": market, "brand": brand,
                                    "ticker": code, "date": date.strftime("%Y-%m-%d"),
                                    "sigma": round(sigma, 2)})
        except Exception as exc:
            # 1銘柄の取得に失敗しても全体は止めず、ログに残します。
            errors.append(f"{code}: {type(exc).__name__}: {exc}")
        print(f"{market}: {n}/{len(master)} {code}")

    # エラーの有無を確認できるよう市場別ログを毎回更新します。
    (BASE / f"errors_{market}.txt").write_text("\n".join(errors), encoding="utf-8")
    return results, charts, {"market": market, "status": "ok",
                             "scanned": len(master), "failed": len(errors)}


def main():
    """日本株と米国株の計算結果を公開用JSONに保存する。"""
    all_results, all_charts, stats = [], {}, []
    for market, filename in CSV_FILES.items():
        results, charts, stat = scan_market(market, filename)
        all_results.extend(results)
        all_charts[market] = charts
        stats.append(stat)

    # プラス・マイナスに関係なく、σの絶対値が大きい順に並べます。
    all_results.sort(key=lambda x: abs(x["sigma"]), reverse=True)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    # results.json: 一覧と更新日時。charts.json: グラフ描画用の株価履歴。
    write_json("results.json", {"updated_at": now, "results": all_results,
                                "stats": stats, "test_limit": TEST_LIMIT})
    write_json("charts.json", all_charts)
    print(f"完了: {len(all_results)}件抽出")
    print("処理状況:", stats)


if __name__ == "__main__":
    main()
