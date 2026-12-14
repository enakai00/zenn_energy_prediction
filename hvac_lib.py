"""hvac_lib : 学習ノートブック（model_development）とスコアリングノートブック（hvac_energy_scoring）で共有する関数。

置き場所: Lakehouse の Files/code/hvac_lib.py
読み込み:
    import sys; sys.path.insert(0, "/lakehouse/default/Files/code")
    import importlib, hvac_lib as H; importlib.reload(H)

学習とスコアリングで「同じ前処理・同じ特徴量」を使うことが目的なので、ここを直したら両方を流し直すこと。
"""
import glob
import json
import os

import numpy as np
import pandas as pd

# ---- 特徴量の定義 ------------------------------------------------------------
CAL = ["slot", "dow", "month", "is_off_day"]
SITE = ["site_type_code", "building_type_code", "electricity_contract_code", "gas_supply_code", "floor_area_m2", "contract_kw"]
LAG = ["lag_48_r", "lag_336_r"]
WX = ["outdoor_temp_c", "cdd", "hdd"]
HV = ["on_ratio", "fan_ratio", "manual_recent", "cool_sp", "heat_sp"]
ONOFF = ["on_ratio", "fan_ratio", "is_cool", "is_heat"]

# 24 時間前に分かるイベント（C_sched 用）。BEMS 自動制御・手動は負荷に反応して起きるので入れない。
SCHED_SOURCES = ("スケジュール", "補完")

# サイト属性のカテゴリ → コード。学習時の対応表を保存してスコアリングで再利用する（cat.codes は値の集合で変わるため）。
SITE_CAT_COLS = ["site_type", "building_type", "electricity_contract", "gas_supply"]


# ---- 祝日 --------------------------------------------------------------------
HOLIDAYS_OK = None   # 直近の get_holidays の結果（True: jpholiday 等で取得できた / False: すべて平日扱い）


def get_holidays(dates, extra_holidays=None, strict=False):
    """日付 → 祝日フラグ。jpholiday が無いと祝日がすべて False になるので、目立つ警告を出す。

    extra_holidays: 年末年始・会社休日など、追加で休日扱いにする日付のリスト（任意）
    strict=True なら jpholiday が無いときに止める（本番のスコアリングではこちらを推奨）。
    """
    global HOLIDAYS_OK
    extra = {pd.Timestamp(d).normalize() for d in (extra_holidays or [])}
    try:
        import jpholiday
        HOLIDAYS_OK = True
        return {d: bool(jpholiday.is_holiday(pd.Timestamp(d).date())) or pd.Timestamp(d) in extra for d in dates}
    except ImportError:
        HOLIDAYS_OK = False
        msg = ("⚠️ jpholiday を読み込めません。祝日がすべて「平日」扱いになり、祝日の予測が大きく外れます。\n"
               "   `%pip install jpholiday` を実行するか、Fabric の環境（Environment）に追加してください。")
        if strict:
            raise ImportError(msg)
        print(msg)   # ノートブック側で warnings を ignore にしているので print で出す
        return {d: pd.Timestamp(d) in extra for d in dates}


# ---- 取り込み・クレンジング ------------------------------------------------------
def load_raw(base):
    sites = pd.read_csv(f"{base}/sites.csv", parse_dates=["open_date", "close_date"])
    files = sorted(glob.glob(f"{base}/energy_usage_30min/energy_usage_30min_*.csv"))
    if not files:
        raise FileNotFoundError(f"{base}/energy_usage_30min/ に CSV がありません。BASE を確認してください。")
    energy_raw = pd.concat([pd.read_csv(p, parse_dates=["timestamp"]) for p in files], ignore_index=True)
    hvac = pd.read_csv(f"{base}/hvac_settings_log.csv", parse_dates=["event_time"])
    return sites, energy_raw, hvac


def clean_energy(raw, sites, z_thr=10.0, grid_end=None):
    """重複除去 → 負値・外れ値を NaN 化（フラグ保持）→ 拠点ごとに 30 分グリッドへ揃える。

    grid_end: グリッドをこの時刻まで伸ばす（スコアリングで未来のコマを作るときに使う）。
    """
    e = raw.drop_duplicates(["site_id", "timestamp"], keep="last").sort_values(["site_id", "timestamp"]).copy()

    e["flag_neg"] = e["electricity_kwh"] < 0
    e.loc[e["flag_neg"], "electricity_kwh"] = np.nan

    # 拠点 × 曜日・時刻の中央値からの乖離（MAD 基準）
    slot = e["timestamp"].dt.dayofweek * 48 + e["timestamp"].dt.hour * 2 + e["timestamp"].dt.minute // 30
    key = [e["site_id"], slot]
    med = e.groupby(key)["electricity_kwh"].transform("median")
    mad = (e["electricity_kwh"] - med).abs().groupby(key).transform("median")
    scale = np.maximum(1.4826 * mad, 0.1 * med.abs()) + 1e-3
    e["flag_outlier"] = (((e["electricity_kwh"] - med).abs() / scale) > z_thr).fillna(False)
    e.loc[e["flag_outlier"], "electricity_kwh"] = np.nan

    e.loc[~e["outdoor_temp_c"].between(-30, 45), "outdoor_temp_c"] = np.nan  # 40℃ 超は実在するので 45℃ 超だけ除外

    parts = []
    for sid, g in e.groupby("site_id"):
        end = g["timestamp"].max() if grid_end is None else max(g["timestamp"].max(), pd.Timestamp(grid_end))
        idx = pd.date_range(g["timestamp"].min(), end, freq="30min", name="timestamp")
        g = g.set_index("timestamp").reindex(idx)
        g["site_id"] = sid
        for c in ["flag_neg", "flag_outlier"]:
            g[c] = g[c].astype("boolean").fillna(False).astype(bool)
        g["outdoor_temp_c"] = g["outdoor_temp_c"].interpolate(limit=4, limit_area="inside")  # 2 時間までの欠損だけ補間
        parts.append(g.reset_index())
    out = pd.concat(parts, ignore_index=True)

    s = sites[["site_id", "open_date", "close_date"]]
    out = out.merge(s, on="site_id", how="left")
    keep = (out["timestamp"] >= out["open_date"]) & (
        out["close_date"].isna() | (out["timestamp"] < out["close_date"] + pd.Timedelta(days=1))
    )
    out = out[keep].drop(columns=["open_date", "close_date"])
    out["flag_missing"] = out["electricity_kwh"].isna() & ~out["flag_neg"] & ~out["flag_outlier"]
    return out.reset_index(drop=True)


# ---- 空調ログ → 30 分ごとの状態 --------------------------------------------------
def fill_missing_stops(hvac):
    """開始が連続している（間の停止が抜けている）箇所に、そのゾーンの通常の停止時刻（中央値）で停止イベントを補う。"""
    ev = hvac.sort_values(["site_id", "zone", "event_time"])
    oo = ev[ev["event_type"].isin(["運転開始", "運転停止"])].copy()
    k = ["site_id", "zone"]
    oo["prev_type"] = oo.groupby(k)["event_type"].shift()
    oo["prev_time"] = oo.groupby(k)["event_time"].shift()
    miss = oo[(oo["event_type"] == "運転開始") & (oo["prev_type"] == "運転開始")]

    st = oo[oo["event_type"] == "運転停止"]
    tod = ((st["event_time"] - st["event_time"].dt.normalize()).dt.total_seconds()).groupby([st["site_id"], st["zone"]]).median()

    rows = []
    for r in miss.itertuples():
        sec = tod.get((r.site_id, r.zone))
        if sec is None or pd.isna(sec):
            continue
        t = r.prev_time.normalize() + pd.Timedelta(seconds=float(sec))
        if t <= r.prev_time:
            t += pd.Timedelta(days=1)
        if t < r.event_time:
            rows.append({"site_id": r.site_id, "zone": r.zone, "event_time": t, "event_type": "運転停止",
                         "mode": "停止", "setpoint_c": np.nan, "fan_speed": np.nan, "changed_by": "補完", "note": "停止の欠落を補完"})
    fixed = pd.concat([hvac, pd.DataFrame(rows)], ignore_index=True) if rows else hvac
    return fixed, len(rows)


def build_hvac_state(hvac, grid_keys, manual_prefix="手動", manual_window_min=120):
    """イベント → 30 分グリッドの拠点単位の状態（稼働率・送風率・冷暖房の平均設定温度・手動変更直後フラグ・ゾーン数）。"""
    ev = hvac.sort_values(["site_id", "zone", "event_time"]).copy()
    ev["is_on_evt"] = np.select([ev["event_type"] == "運転開始", ev["event_type"] == "運転停止"], [1.0, 0.0], default=np.nan)
    grp = ev.groupby(["site_id", "zone"])
    ev["is_on_evt"] = grp["is_on_evt"].ffill()
    ev["mode_f"] = grp["mode"].ffill()
    ev["setpoint_f"] = grp["setpoint_c"].ffill()
    ev.loc[ev["mode_f"] == "停止", "is_on_evt"] = 0.0
    ev["manual"] = ev["changed_by"].fillna("").str.startswith(manual_prefix)

    zones = ev[["site_id", "zone"]].drop_duplicates()
    g = grid_keys[["site_id", "timestamp"]].merge(zones, on="site_id").sort_values("timestamp")
    ev = ev.sort_values("event_time")
    st = pd.merge_asof(
        g, ev[["site_id", "zone", "event_time", "is_on_evt", "mode_f", "setpoint_f", "manual"]],
        left_on="timestamp", right_on="event_time", by=["site_id", "zone"], direction="backward",
    )
    on = st["is_on_evt"].fillna(0.0) == 1.0
    st["is_on"] = on.astype(int)
    st["cool_sp"] = st["setpoint_f"].where(on & (st["mode_f"] == "冷房"))
    st["heat_sp"] = st["setpoint_f"].where(on & (st["mode_f"] == "暖房"))
    st["is_fan"] = (on & (st["mode_f"] == "送風")).astype(int)
    mins = (st["timestamp"] - st["event_time"]).dt.total_seconds() / 60
    st["manual_recent"] = (st["manual"].astype("boolean").fillna(False).astype(bool) & (mins <= manual_window_min)).astype(int)

    agg = st.groupby(["site_id", "timestamp"]).agg(
        n_zones=("zone", "nunique"), n_on=("is_on", "sum"), n_fan=("is_fan", "sum"),
        cool_sp=("cool_sp", "mean"), heat_sp=("heat_sp", "mean"), manual_recent=("manual_recent", "max"),
    ).reset_index()
    agg["on_ratio"] = agg["n_on"] / agg["n_zones"]
    agg["fan_ratio"] = agg["n_fan"] / agg["n_zones"]
    agg["is_cool"] = agg["cool_sp"].notna().astype(int)
    agg["is_heat"] = agg["heat_sp"].notna().astype(int)
    return agg.drop(columns=["n_on", "n_fan"])   # n_zones は特徴量には使わないが、ピーク対策（ゾーン単位の操作）で使う


def sched_events(hvac_fixed):
    """スケジュール由来（＋補完）のイベントだけ。C_sched（本番モデル）はこれだけで空調状態を作る。"""
    return hvac_fixed[hvac_fixed["changed_by"].isin(SCHED_SOURCES)]


def template_schedule(sched_ev, start, end, days_back=7):
    """[start, end) の空調スケジュールを「days_back 日前の同じ時刻のスケジュール」で作る（スケジュール表が無いときの代用）。

    曜日が同じになるよう既定は 7 日前。祝日をまたぐと外れるので、本番では BEMS のスケジュール表で置き換えること。
    """
    lag = pd.Timedelta(days=days_back)
    src = sched_ev[(sched_ev["event_time"] >= pd.Timestamp(start) - lag) & (sched_ev["event_time"] < pd.Timestamp(end) - lag)].copy()
    src["event_time"] = src["event_time"] + lag
    src["note"] = f"{days_back}日前のスケジュールを複写"
    return src


# ---- 特徴量 -------------------------------------------------------------------
def site_code_maps(sites):
    """カテゴリ → コードの対応表（学習時に保存し、スコアリングで同じものを使う）。"""
    return {c: {str(v): i for i, v in enumerate(sorted(sites[c].dropna().astype(str).unique()))} for c in SITE_CAT_COLS}


def add_temp_features(df, col="outdoor_temp_c"):
    t = df[col]
    df["cdd"] = (t - 24).clip(lower=0)
    df["hdd"] = (18 - t).clip(lower=0)
    return df


def build_frame(energy, hvac_state, sites, code_maps=None, extra_holidays=None, strict_holidays=False):
    """エネルギーの 30 分グリッド ＋ 空調状態 ＋ 拠点属性 ＋ カレンダー ＋ ラグ。

    energy は拠点ごとに連続した 30 分グリッドであること（clean_energy の出力）。ラグは shift で作るため。
    """
    code_maps = code_maps or site_code_maps(sites)
    df = energy.merge(hvac_state, on=["site_id", "timestamp"], how="left")
    s = sites[["site_id"] + SITE_CAT_COLS + ["floor_area_m2", "contract_kw"]].copy()
    for c in SITE_CAT_COLS:
        s[c + "_code"] = s[c].astype(str).map(code_maps[c]).fillna(-1).astype(int)
    df = df.merge(s, on="site_id", how="left")

    ts = df["timestamp"]
    df["slot"] = ts.dt.hour * 2 + ts.dt.minute // 30
    df["dow"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    day = ts.dt.normalize()
    hol = get_holidays(day.unique(), extra_holidays=extra_holidays, strict=strict_holidays)
    df["is_off_day"] = ((df["dow"] >= 5) | day.map(hol).astype(bool)).astype(int)

    add_temp_features(df)
    for c in ["on_ratio", "fan_ratio", "manual_recent", "is_cool", "is_heat"]:
        if c in df:
            df[c] = df[c].fillna(0)
    if "n_zones" in df:
        df["n_zones"] = df["n_zones"].fillna(1)

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("site_id")["electricity_kwh"]
    df["lag_48"], df["lag_336"] = g.shift(48), g.shift(336)
    return df


def add_scale(df, scale):
    df["scale"] = df["site_id"].map(scale)
    df["y"] = df["electricity_kwh"] / df["scale"]
    df["lag_48_r"] = df["lag_48"] / df["scale"]
    df["lag_336_r"] = df["lag_336"] / df["scale"]
    return df


def predict_kwh(booster_or_model, feats, frame):
    """LGBMRegressor でも lgb.Booster でも予測できるようにする。戻り値は kWh。"""
    return np.asarray(booster_or_model.predict(frame[feats])) * frame["scale"].values


# ---- 気温予報の誤差を模したノイズ ---------------------------------------------------
def forecast_like_temp(df, sigma0=0.8, sigma48=1.5, phi=0.95, issue_slot=0, seed=0, col="outdoor_temp_c"):
    """実績気温に「予報誤差らしい」ノイズを足す。

    - 予報は毎日 issue_slot（既定 0:00）に出し、そこから 48 コマ先まで使う想定。リード h（1〜48）で標準偏差を
      sigma0 → sigma48 に線形に広げる。
    - 誤差は時間方向に強く相関する（予報は「1 日中ずっと高めに外す」ことが多い）ので AR(1)（係数 phi）で作る。
    戻り値: ノイズ入りの気温（Series）。cdd/hdd は add_temp_features で作り直すこと。
    """
    rng = np.random.default_rng(seed)
    out = df[col].astype(float)
    lead = ((df["timestamp"].dt.hour * 2 + df["timestamp"].dt.minute // 30) - issue_slot) % 48 + 1   # 1..48
    sigma = sigma0 + (sigma48 - sigma0) * (lead - 1) / 47
    issue_day = (df["timestamp"] - pd.to_timedelta(issue_slot * 30, unit="min")).dt.normalize()
    # site × 発表日ごとに長さ 48 の AR(1) 系列（分散 1）を作り、リードで引き当てる
    block = pd.factorize(pd.MultiIndex.from_arrays([df["site_id"].astype(str), issue_day]))[0]
    z = rng.standard_normal((block.max() + 1, 48))
    ar = np.empty_like(z)
    ar[:, 0] = z[:, 0]
    for h in range(1, 48):
        ar[:, h] = phi * ar[:, h - 1] + np.sqrt(1 - phi ** 2) * z[:, h]
    noise = ar[block, lead.values - 1]
    return out + noise * sigma.values


# ---- 直近の実測による補正（ストリームを使う意味） ----------------------------------------
def recent_ratio(actual, pred, k=6, clip=(0.7, 1.3)):
    """直近 k コマの「実測合計 / 予測合計」。どちらかが欠けたコマは除いて計算する。"""
    a, p = np.asarray(actual, float)[-k:], np.asarray(pred, float)[-k:]
    m = ~np.isnan(a) & ~np.isnan(p)
    if m.sum() < max(2, k // 2) or p[m].sum() <= 0:
        return 1.0
    return float(np.clip(a[m].sum() / p[m].sum(), *clip))


def apply_recent_correction(pred_future, r, tau=8.0):
    """リード h（1, 2, ...）のコマに 1 + (r-1)·exp(-(h-1)/tau) を掛ける。直近ほど強く、先ほど弱く効かせる。"""
    h = np.arange(len(pred_future))
    return np.asarray(pred_future, float) * (1 + (r - 1) * np.exp(-h / tau))


# ---- ピーク対策の what-if -------------------------------------------------------
def _peak_window(ratio, thr, pad=1, min_len=2):
    """最大のコマを含み、しきい値以上が続いている区間（＋前後 pad コマ）。離れた別のピークは含めない。"""
    ratio = np.asarray(ratio, float)
    c = int(np.nanargmax(ratio))
    if ratio[c] < thr:                                   # しきい値に届かない場合は最大コマの前後を対象にする（デモ用）
        lo, hi = max(0, c - min_len // 2), min(len(ratio) - 1, c + min_len // 2)
    else:
        lo = hi = c
        while lo > 0 and ratio[lo - 1] >= thr:
            lo -= 1
        while hi < len(ratio) - 1 and ratio[hi + 1] >= thr:
            hi += 1
    return max(0, lo - pad), min(len(ratio) - 1, hi + pad)


def _cap_setpoints(x, idx, cool_delta, heat_delta, cool_max, heat_min, cool_min=22.0):
    c = x.loc[idx, "cool_sp"]
    new_c = c + cool_delta
    new_c = np.where(cool_delta > 0, np.minimum(new_c, np.maximum(c, cool_max)), np.maximum(new_c, np.minimum(c, cool_min)))
    x.loc[idx, "cool_sp"] = np.where(c.notna(), new_c, np.nan)
    h = x.loc[idx, "heat_sp"]
    x.loc[idx, "heat_sp"] = np.where(h.notna(), np.maximum(h - heat_delta, np.minimum(h, heat_min)), np.nan)


def peak_action_options(x0, idx_win, idx_pre, cool_max=28.0, heat_min=20.0):
    """ピーク帯（idx_win）だけに効く操作の候補。戻り値は {名前: (変更後の特徴量, 説明)}。

    集約特徴量（稼働率・送風率・平均設定温度）を書き換える近似であることに注意。
    """
    opts = {}
    n = x0["n_zones"].clip(lower=1)

    x = x0.copy(); _cap_setpoints(x, idx_win, 1, 1, cool_max, heat_min)
    opts["設定温度 1℃ 緩和（ピーク帯のみ）"] = (x, "ピークの前後だけ冷房 +1℃／暖房 −1℃")

    x = x0.copy(); _cap_setpoints(x, idx_win, 2, 2, cool_max, heat_min)
    opts["設定温度 2℃ 緩和（ピーク帯のみ）"] = (x, "ピークの前後だけ冷房 +2℃／暖房 −2℃")

    if x0.loc[idx_win, "cool_sp"].notna().any() and len(idx_pre):
        x = x0.copy()
        _cap_setpoints(x, idx_pre, -1, 0, cool_max, heat_min)     # ピーク前に 1℃ 下げて冷やしておく
        _cap_setpoints(x, idx_win, 2, 0, cool_max, heat_min)      # ピーク中は 2℃ 上げる
        opts["プレクール（事前に −1℃ → ピーク中 +2℃）"] = (x, "ピーク 2 時間前から 1℃ 下げ、ピーク中は 2℃ 上げる")

    # 送風へ切り替え：冷暖房中のゾーンを 1 つ送風に（稼働率は変えず、送風率を 1/ゾーン数 上げる）
    # ゾーンが 1 つの拠点では拠点全体の冷暖房を止めることになるので、2 ゾーン以上のコマだけを対象にする
    hvac_zones = (x0["on_ratio"] - x0["fan_ratio"]) * n
    can = idx_win[((hvac_zones.loc[idx_win] >= 1 - 1e-9) & (x0.loc[idx_win, "n_zones"] >= 2)).values]
    if len(can):
        x = x0.copy()
        x.loc[can, "fan_ratio"] = (x.loc[can, "fan_ratio"] + 1 / n.loc[can]).clip(upper=x.loc[can, "on_ratio"])
        none_left = can[(hvac_zones.loc[can] < 2 - 1e-9).values]          # 冷暖房のゾーンが残らないコマ
        x.loc[none_left, ["cool_sp", "heat_sp"]] = np.nan
        x.loc[none_left, ["is_cool", "is_heat"]] = 0
        opts["1 ゾーンを送風に切り替え"] = (x, "冷暖房中のゾーンを 1 つ、ピーク帯だけ送風運転にする")

    # 1 ゾーンを停止：常に 1 ゾーンだけ止まるよう輪番（2 ゾーン以上で稼働中のコマのみ）
    can = idx_win[((x0.loc[idx_win, "on_ratio"] * n.loc[idx_win]) >= 2 - 1e-9).values]
    if len(can):
        x = x0.copy()
        x.loc[can, "on_ratio"] = x.loc[can, "on_ratio"] - 1 / n.loc[can]
        x.loc[can, "fan_ratio"] = np.minimum(x.loc[can, "fan_ratio"], x.loc[can, "on_ratio"])
        opts["1 ゾーンを停止"] = (x, "ピーク帯は 30 分ずつ輪番で 1 ゾーンを止める")
    return opts


# 快適性への影響が小さい順（同じく基準を下回るなら前のものを勧める）
ACTION_PRIORITY = [
    "設定温度 1℃ 緩和（ピーク帯のみ）",
    "1 ゾーンを送風に切り替え",
    "プレクール（事前に −1℃ → ピーク中 +2℃）",
    "1 ゾーンを停止",
    "設定温度 2℃ 緩和（ピーク帯のみ）",
]


def peak_actions(model, feats, horizon, thr, alert_margin=0.95, pre_slots=4, cool_max=28.0, heat_min=20.0,
                 base_pred=None):
    """1 拠点分の予測期間（horizon：特徴量つき、時刻順）について、ピーク帯の対策候補を評価する。

    base_pred: 基準の予測 kWh（直近補正後のもの）。与えた場合、各対策の効果は「モデル上の変化率」をこれに掛けて出す。
    戻り値: (候補ごとの評価 DataFrame, 推奨候補の行 or None, ピーク帯 (開始時刻, 終了時刻))
    """
    x0 = horizon.reset_index(drop=True).copy()
    raw0 = predict_kwh(model, feats, x0)
    base = raw0 if base_pred is None else np.asarray(base_pred, float)
    ckw = float(x0["contract_kw"].iloc[0])
    ratio0 = base * 2 / ckw
    target = thr * alert_margin                     # 「注意」ラインを下回ることを目標にする
    lo, hi = _peak_window(ratio0, target)
    idx_win = x0.index[lo:hi + 1]
    idx_pre = x0.index[max(0, lo - pre_slots):lo]

    rows = []
    for name, (x, desc) in peak_action_options(x0, idx_win, idx_pre, cool_max, heat_min).items():
        raw = predict_kwh(model, feats, x)
        p = base * np.divide(raw, raw0, out=np.ones_like(raw), where=raw0 > 0)
        r = p * 2 / ckw
        rows.append({"action": name, "description": desc,
                     "peak_ratio_before": ratio0.max(), "peak_ratio_after": r.max(),
                     "window_kwh_saved": (base[lo:hi + 1] - p[lo:hi + 1]).sum(),
                     "total_kwh_change": (p - base).sum(),
                     "below_target": r.max() < target})
    res = pd.DataFrame(rows)
    if res.empty:
        return res, None, (x0["timestamp"].iloc[lo], x0["timestamp"].iloc[hi])
    res["priority"] = res["action"].map({a: i for i, a in enumerate(ACTION_PRIORITY)})
    res = res.sort_values("priority").reset_index(drop=True)
    eff = res[res["peak_ratio_after"] < res["peak_ratio_before"] - 1e-9]   # ピークが下がる候補だけを推奨の対象にする
    if eff.empty:                                   # どの候補もピークを下げない → 推奨なし
        rec = None
    else:
        ok = eff[eff["below_target"]]
        rec = ok.iloc[0] if len(ok) else eff.loc[eff["peak_ratio_after"].idxmin()]
    return res, rec, (x0["timestamp"].iloc[lo], x0["timestamp"].iloc[hi] + pd.Timedelta(minutes=30))


def alert_level(peak_ratio, thr, alert_margin=0.95):
    if peak_ratio >= thr:
        return "警告"
    if peak_ratio >= thr * alert_margin:
        return "注意"
    return "なし"


def _pct(x):
    """比率を小数 1 桁の % で表す。基準のように切りのよい値は「47%」のように .0 を省く。"""
    t = f"{x:.1%}"
    return t.replace(".0%", "%")


def alert_message(site_id, level, peak_time, peak_ratio, thr, window, rec, alert_margin=0.95):
    """Activator の通知やリアルタイム ダッシュボードにそのまま出せる文章（テンプレート）。LLM で言い換える場合の材料にもなる。"""
    if level == "なし":
        return f"{site_id}: 今後 24 時間、注意ライン（契約電力の {thr * alert_margin:.1%}）を超えるピークは予測されていません（最大 {peak_ratio:.1%}）。"
    w0, w1 = window
    s = (f"【{level}】{site_id}: {peak_time:%m/%d %H:%M} ごろ、30 分デマンドが契約電力の {peak_ratio:.1%} に達する見込みです"
         f"（基準 {_pct(thr)}、注意ライン {thr * alert_margin:.1%}）。")
    if rec is None:
        return s + " 空調で調整できる操作が見つかりません。設備側の負荷（生産・照明など）を確認してください。"
    fmt = "%H:%M" if (w0.normalize() == peak_time.normalize() and w1 - w0 <= pd.Timedelta(hours=12)) else "%m/%d %H:%M"
    s += f" 推奨: {w0.strftime(fmt)}〜{w1.strftime(fmt)} に「{rec['action']}」（{rec['description']}）。"
    after = rec["peak_ratio_after"]
    drop_pt = (peak_ratio - after) * 100              # 下げ幅（ポイント）
    if rec["below_target"]:
        return s + f"ピークは {after:.1%} に下がり、注意ラインを下回る見込みです。"
    if drop_pt < 1.0:                                 # 下げ幅が 1 ポイント未満なら効果が小さいことを明記する
        return s + (f"ピークは {after:.1%} まで下がる見込みですが、下げ幅は {drop_pt:.1f} ポイントと小さく、注意ラインはまだ上回ります。"
                    "生産設備・照明など、空調以外の負荷の調整も検討してください。")
    return s + (f"ピークは {after:.1%} まで下がる見込みですが、注意ラインはまだ上回ります。"
                "生産設備・照明など、空調以外の負荷の調整も検討してください。")


# ---- 成果物の保存・読み込み --------------------------------------------------------
def save_artifacts(model_dir, name, booster, feats, meta):
    os.makedirs(model_dir, exist_ok=True)
    booster.save_model(f"{model_dir}/{name}.txt")
    json.dump(feats, open(f"{model_dir}/{name}_features.json", "w"), ensure_ascii=False)
    json.dump(meta, open(f"{model_dir}/{name}_meta.json", "w"), ensure_ascii=False, indent=2, default=str)


def load_artifacts(model_dir, name="prod"):
    import lightgbm as lgb
    booster = lgb.Booster(model_file=f"{model_dir}/{name}.txt")
    feats = json.load(open(f"{model_dir}/{name}_features.json"))
    meta = json.load(open(f"{model_dir}/{name}_meta.json"))
    scale = pd.read_csv(f"{model_dir}/site_scale.csv", index_col=0).iloc[:, 0]
    return booster, feats, meta, scale
