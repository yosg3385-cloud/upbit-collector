"""업비트 15분봉 패턴 자동 수집기 (깃허브 액션에서 30분마다 실행)

하는 일
1) 24시간 거래대금이 기준 근처 이상인 종목만 골라 15분봉을 받는다.
2) config.json 의 조건을 계산해서
     - 켜진 조건을 모두 만족하면 SIGNAL
     - 딱 1개(설정값)만 모자라면 NEAR (비슷했던 자리) 로 기록한다.
3) SIGNAL 은 차트 이미지(PNG)도 저장한다.
4) 이전에 기록한 자리 중 15봉이 지난 것은 결과(성공/실패/만료)를 자동으로 채운다.
결과: data/signals.csv, charts/*.png, data/run_log.csv
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import requests
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 'https://api.upbit.com/v1'
KST = 'Asia/Seoul'
BAR = pd.Timedelta(minutes=15)
sess = requests.Session()

COLS = ['id', 'set', 'type', 'coin', 'bar_kst', 'bar_utc', 'close', 'turnover24_mil', 'range24_pct',
        'rsi', 'rsi_peak', 'rsi_trough', 'rsi_depth', 'pullback_pct', 'spanb_dist_pct',
        'tenkan_dist_pct', 'since_below', 'since_touch', 'higher_low', 'passed', 'failed',
        'n_failed', 'status', 'entry_price', 'outcome', 'ret_net_pct', 'bars_held',
        'mfe_pct', 'mae_pct', 'labeled_kst', 'chart']


# ---------------------------------------------------------------- 업비트 API
def get_json(url, params, tries=6):
    last = None
    for t in range(tries):
        try:
            r = sess.get(url, params=params, timeout=20)
            last = r.status_code
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(1.5 + t)
                continue
        except requests.RequestException:
            pass
        time.sleep(0.6 + 0.6 * t)
    raise RuntimeError(f'요청 실패({last}): {url}')


def krw_markets():
    ms = get_json(f'{BASE}/market/all', {'isDetails': 'false'})
    return sorted(m['market'] for m in ms if m['market'].startswith('KRW-'))


def tickers_turnover(markets):
    out = {}
    for k in range(0, len(markets), 100):
        chunk = markets[k:k + 100]
        data = get_json(f'{BASE}/ticker', {'markets': ','.join(chunk)})
        for d in data:
            out[d['market']] = float(d.get('acc_trade_price_24h') or 0)
        time.sleep(0.11)
    return out


def fetch_candles(market, last_bar, count):
    rows, to = [], None
    while len(rows) < count:
        params = {'market': market, 'count': min(200, count - len(rows))}
        if to:
            params['to'] = to
        data = get_json(f'{BASE}/candles/minutes/15', params)
        time.sleep(0.11)
        if not data:
            break
        rows += data
        if len(data) < params['count']:
            break
        to = data[-1]['candle_date_time_utc'] + 'Z'
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df['time'] = pd.to_datetime(df['candle_date_time_utc'], utc=True)
    df = df.rename(columns={'opening_price': 'open', 'high_price': 'high', 'low_price': 'low',
                            'trade_price': 'close', 'candle_acc_trade_price': 'turnover'})
    df = df[['time', 'open', 'high', 'low', 'close', 'turnover']]
    df = df[df['time'] <= last_bar]                       # 아직 진행 중인 봉은 제외
    df = df.drop_duplicates('time').sort_values('time').set_index('time')
    if len(df) < 150:
        return None
    full = pd.date_range(df.index[0], last_bar, freq='15min')
    df = df.reindex(full)                                 # 거래 없던 봉은 직전 종가로 채움
    df['close'] = df['close'].ffill()
    for c in ('open', 'high', 'low'):
        df[c] = df[c].fillna(df['close'])
    df['turnover'] = df['turnover'].fillna(0)
    return df


# ---------------------------------------------------------------- 지표와 조건 (백테스트 노트북과 같은 계산)
def since_last(event):
    n = len(event)
    ar = np.arange(n)
    last = np.maximum.accumulate(np.where(event, ar, -10**9))
    prev = np.concatenate([[-10**9], last[:-1]])
    return np.where(prev > -10**8, ar - prev, 10**9)


def build_features(df, P):
    h, l, c, o = df['high'], df['low'], df['close'], df['open']
    n = len(df)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    raw_a = (tenkan + kijun) / 2
    raw_b = (h.rolling(52).max() + l.rolling(52).min()) / 2
    spanB = raw_b.shift(26)
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = np.where(dn == 0, np.where(up == 0, 50.0, 100.0), rsi)
    cv, lv, hv = c.values, l.values, h.values
    sb = spanB.values

    f = dict(n=n, close=cv, open=o.values, high=hv, low=lv, rsi=rsi,
             tenkan=tenkan.values, kijun=kijun.values, spanB=sb,
             raw_a=raw_a.values, raw_b=raw_b.values)
    f['turn24'] = (df['turnover'].rolling(96).sum() / 1e6).values
    f['range24'] = (h.rolling(96).max() / l.rolling(96).min() - 1).values
    a, b = P['HL_RECENT'], P['HL_PREV']
    f['hl'] = (l.rolling(a).min() > l.shift(a).rolling(b).min()).values
    f['above_tenkan'] = (c > tenkan).values
    f['above_b'] = cv > sb
    f['since_below'] = since_last(cv < sb)
    tol = P['TOUCH_TOL']
    f['since_touch'] = since_last((lv <= sb * (1 + tol)) & (cv >= sb * (1 - tol)))

    W = P['RSI_WIN']
    pk = np.full(n, np.nan); tr = np.full(n, np.nan)
    if n >= W:
        win = sliding_window_view(rsi, W)
        idx = win.argmax(axis=1)
        pk[W - 1:] = win.max(axis=1)
        tr[W - 1:] = np.where(np.arange(W)[None, :] >= idx[:, None], win, np.inf).min(axis=1)
    f['rsi_pk'], f['rsi_tr'] = pk, tr

    L = P['PEAK_LOOKBACK']
    pb = np.full(n, np.nan)
    if n >= L:
        hw = sliding_window_view(hv, L)
        lw = sliding_window_view(lv, L)
        ih = hw.argmax(axis=1)
        ph = hw.max(axis=1)
        low_after = np.where(np.arange(L)[None, :] > ih[:, None], lw, np.inf).min(axis=1)
        val = (ph - low_after) / ph
        val[~np.isfinite(val)] = np.nan
        pb[L - 1:] = val
    f['pb'] = pb

    BL = P['BASE_LOOKBACK']
    age = np.full(n, np.nan)
    if n >= BL:
        age[BL - 1:] = (BL - 1) - sliding_window_view(lv, BL).argmin(axis=1)
    f['base_age'] = age
    return f


def signal_mask(f, P, ON, skip=None):
    m = np.ones(f['n'], bool)
    def use(k):
        return ON.get(k, False) and k != skip
    with np.errstate(invalid='ignore'):
        if use('turnover'):     m &= f['turn24'] >= P['MIN_TURNOVER_MIL']
        if use('range24'):      m &= f['range24'] >= P['MIN_RANGE_PCT'] / 100
        if use('higher_low'):   m &= f['hl']
        if use('above_tenkan'): m &= f['above_tenkan']
        if use('spanb'):
            brk = f['above_b'] & (f['since_below'] <= P['CROSS_BARS'])
            sup = f['above_b'] & (f['since_touch'] <= P['TOUCH_BARS'])
            m &= {'breakout': brk, 'support': sup, 'both': brk | sup, 'above': f['above_b']}[P['SPANB_MODE']]
        had60 = f['rsi_pk'] >= P['RSI_PEAK_MIN']
        if use('rsi60'):        m &= had60
        if use('rsi_trough'):   m &= had60 & (f['rsi_tr'] >= P['RSI_TROUGH_MIN'])
        if use('rsi_rebound'):  m &= had60 & (f['rsi'] >= f['rsi_tr'] + P['RSI_REBOUND'])
        if use('rsi_depth'):    m &= had60 & ((f['rsi_pk'] - f['rsi_tr']) <= P['RSI_DEPTH_MAX'])
        if use('pullback'):     m &= f['pb'] >= P['MIN_PULLBACK_PCT'] / 100
        if use('base_hold'):    m &= f['base_age'] >= P['BASE_BARS']
    return m


# ---------------------------------------------------------------- 결과 판정
def label_outcome(df, i, cfg):
    M, T, S = cfg['MAX_BARS'], cfg['TARGET'], cfg['STOP']
    n = len(df)
    if i + M > n - 1:
        return None                                       # 아직 15봉이 안 지났음
    entry = float(df['open'].values[i + 1])
    sh = df['high'].values[i + 1:i + 1 + M]
    sl_ = df['low'].values[i + 1:i + 1 + M]
    tp, sp = entry * (1 + T), entry * (1 - S)
    hit_s, hit_t = np.nonzero(sl_ <= sp)[0], np.nonzero(sh >= tp)[0]
    fs = hit_s[0] if len(hit_s) else M + 1
    ft = hit_t[0] if len(hit_t) else M + 1
    if fs <= ft and fs < M:
        outcome, gross, held = '실패', -S, fs + 1          # 같은 봉에서 둘 다 닿으면 손절 우선
    elif ft < fs and ft < M:
        outcome, gross, held = '성공', T, ft + 1
    else:
        outcome, gross, held = '만료', float(df['close'].values[i + M]) / entry - 1, M
    cost = 2 * (cfg['FEE'] + cfg['SLIP'])
    return dict(entry_price=entry, outcome=outcome, ret_net_pct=(gross - cost) * 100, bars_held=held,
                mfe_pct=(sh.max() / entry - 1) * 100, mae_pct=(sl_.min() / entry - 1) * 100)


# ---------------------------------------------------------------- 차트 이미지
def make_chart(df, f, i, path, title, info, cfg):
    B = cfg['CHART_BARS']
    s, e = max(0, i - B + 1), i + 1
    x = np.arange(e - s)
    o, h, l, c = (df[k].values[s:e] for k in ('open', 'high', 'low', 'close'))
    col = np.where(c >= o, '#d6453d', '#2f6fdb')
    fig, (ax, av, ar) = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True,
                                     gridspec_kw={'height_ratios': [5, 1.3, 1.6], 'hspace': 0.06})
    ax.vlines(x, l, h, color=col, linewidth=0.8)
    ax.bar(x, np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.0008), bottom=np.minimum(o, c),
           color=col, width=0.7)
    ax.plot(x, f['tenkan'][s:e], color='#f2c200', lw=1.3)
    ax.plot(x, f['kijun'][s:e], color='#7a1f2b', lw=1.0)
    ridx = np.arange(max(0, s - 26), e)
    px = ridx + 26 - s                                    # 구름은 26봉 앞에 그려짐
    ra, rb = f['raw_a'][ridx], f['raw_b'][ridx]
    ax.fill_between(px, ra, rb, where=ra >= rb, color='#2e7d32', alpha=0.18, interpolate=True)
    ax.fill_between(px, ra, rb, where=ra < rb, color='#c62828', alpha=0.18, interpolate=True)
    ax.plot(px, rb, color='#f1a0a4', lw=1.2)
    ax.plot(px, ra, color='#9bd0a1', lw=1.0)
    ax.axvline(x[-1], color='gray', ls='--', lw=0.8)
    lo, hi = np.nanmin(l), np.nanmax(h)
    ax.set_ylim(lo - (hi - lo) * 0.04, hi + (hi - lo) * 0.04)
    ax.set_xlim(-1, len(x) + 27)
    ax.set_title(title, fontsize=11, loc='left')
    ax.text(0.01, 0.02, info, transform=ax.transAxes, fontsize=8.5, va='bottom', family='monospace',
            bbox=dict(boxstyle='round', fc='white', alpha=0.7, ec='#cccccc'))
    av.bar(x, df['turnover'].values[s:e] / 1e8, color=col, width=0.7)
    av.set_ylabel('turnover (100M KRW)', fontsize=7)
    ar.plot(x, f['rsi'][s:e], color='#7e57c2', lw=1.2)
    ar.axhline(60, color='gray', ls='--', lw=0.7); ar.axhline(45, color='gray', ls=':', lw=0.7)
    ar.set_ylim(10, 100); ar.set_ylabel('RSI14', fontsize=8)
    ticks = list(range(0, len(x), max(1, len(x) // 7)))
    ar.set_xticks(ticks)
    ar.set_xticklabels([df.index[s + t].tz_convert(KST).strftime('%m-%d %H:%M') for t in ticks], fontsize=8)
    fig.savefig(path, dpi=75, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- 기록
def rnd(v, nd=2):
    try:
        v = float(v)
        return round(v, nd) if np.isfinite(v) else ''
    except Exception:
        return ''


def make_record(kind, sym, f, i, t, passed, failed, set_name):
    sb, tk = f['spanB'][i], f['tenkan'][i]
    return {
        'id': f"{sym}|{t.strftime('%Y%m%d%H%M')}", 'set': set_name, 'type': kind, 'coin': sym,
        'bar_kst': t.tz_convert(KST).strftime('%Y-%m-%d %H:%M'),
        'bar_utc': t.strftime('%Y-%m-%dT%H:%M:%S'),
        'close': f['close'][i], 'turnover24_mil': rnd(f['turn24'][i], 0), 'range24_pct': rnd(f['range24'][i] * 100),
        'rsi': rnd(f['rsi'][i], 1), 'rsi_peak': rnd(f['rsi_pk'][i], 1), 'rsi_trough': rnd(f['rsi_tr'][i], 1),
        'rsi_depth': rnd(f['rsi_pk'][i] - f['rsi_tr'][i], 1), 'pullback_pct': rnd(f['pb'][i] * 100),
        'spanb_dist_pct': rnd((f['close'][i] / sb - 1) * 100) if np.isfinite(sb) else '',
        'tenkan_dist_pct': rnd((f['close'][i] / tk - 1) * 100) if np.isfinite(tk) else '',
        'since_below': int(min(f['since_below'][i], 999)), 'since_touch': int(min(f['since_touch'][i], 999)),
        'higher_low': int(bool(f['hl'][i])), 'passed': ','.join(passed), 'failed': ','.join(failed),
        'n_failed': len(failed), 'status': 'pending', 'entry_price': '', 'outcome': '', 'ret_net_pct': '',
        'bars_held': '', 'mfe_pct': '', 'mae_pct': '', 'labeled_kst': '', 'chart': ''}


def load_log(path, set_name):
    if os.path.exists(path):
        df = pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
        for c in COLS:
            if c not in df.columns:
                df[c] = ''
        df.loc[df['set'] == '', 'set'] = set_name
        return df[COLS]
    return pd.DataFrame(columns=COLS)


def resolve_sets(cfg):
    """조건식 묶음 읽기. 예전 형식(ON/P만 있는 설정)이면 A 하나로 취급"""
    if 'SETS' not in cfg:
        return {'A': {'ON': cfg['ON'], 'P': cfg['P']}}
    sets = {}
    for name, d in cfg['SETS'].items():
        if name.startswith('_'):
            continue
        if 'base' in d:
            b = sets[d['base']]
            sets[name] = {'ON': {**b['ON'], **d.get('ON_override', {})},
                          'P': {**b['P'], **d.get('P_override', {})}}
        else:
            sets[name] = {'ON': d['ON'], 'P': d['P']}
    return sets


WINDOW_KEYS = ['HL_RECENT', 'HL_PREV', 'TOUCH_TOL', 'RSI_WIN', 'PEAK_LOOKBACK', 'BASE_LOOKBACK']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--now', default=None, help='시험용: 현재 시각(UTC, 예 2026-12-02T05:10:00)')
    ap.add_argument('--data-dir', default=os.path.join(HERE, 'data'))
    ap.add_argument('--chart-dir', default=os.path.join(HERE, 'charts'))
    ap.add_argument('--config', default=os.path.join(HERE, 'config.json'))
    args = ap.parse_args()

    cfg = json.load(open(args.config, encoding='utf-8'))
    sets = resolve_sets(cfg)
    os.makedirs(args.data_dir, exist_ok=True); os.makedirs(args.chart_dir, exist_ok=True)
    log_path = os.path.join(args.data_dir, 'run_log.csv')

    def sig_path(name):
        d = os.path.join(args.data_dir, name)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, 'signals.csv')

    legacy = os.path.join(args.data_dir, 'signals.csv')      # 예전 한 개짜리 기록 → A 폴더로 이동
    if 'A' in sets and os.path.exists(legacy) and not os.path.exists(sig_path('A')):
        os.replace(legacy, sig_path('A'))
        print('예전 data/signals.csv 를 data/A/signals.csv 로 옮겼습니다')

    now = pd.Timestamp(args.now, tz='UTC') if args.now else pd.Timestamp.now(tz='UTC')
    last_bar = now.floor('15min') - BAR                   # 마지막으로 완성된 봉의 시작 시각
    print(f'[{now.tz_convert(KST):%Y-%m-%d %H:%M} KST] 수집 시작, 조건식 {list(sets)}, 마지막 완성 봉 {last_bar.tz_convert(KST):%H:%M} 시작')

    logs = {name: load_log(sig_path(name), name) for name in sets}
    errors = 0
    markets = krw_markets()
    turn = tickers_turnover(markets)
    mins = [d['P']['MIN_TURNOVER_MIL'] for d in sets.values() if d['ON'].get('turnover')] or [0]
    floor_won = min(mins) * 1e6 * 0.8
    cands = sorted([m for m in markets if turn.get(m, 0) >= floor_won], key=lambda m: -turn[m])
    cands = cands[:cfg['MAX_COINS_PER_RUN']]
    pend_coins = []
    for lg in logs.values():
        pend_coins += list(lg.loc[lg['status'] == 'pending', 'coin'])
    need = list(dict.fromkeys(cands + pend_coins))
    print(f'후보 종목 {len(cands)}개 (거래대금 기준), 결과 대기 {len(pend_coins)}건')

    frames = {}
    for m in need:
        try:
            df = fetch_candles(m, last_bar, cfg['FETCH_BARS'])
            if df is not None:
                frames[m] = df
        except Exception as ex:
            errors += 1
            print(f'  {m} 받기 실패: {ex}')

    # 1) 결과 대기 건 판정 (조건식마다)
    labeled = {name: 0 for name in sets}
    for name, old in logs.items():
        for k, row in old[old['status'] == 'pending'].iterrows():
            df = frames.get(row['coin'])
            if df is None:
                continue
            t = pd.Timestamp(row['bar_utc'], tz='UTC')
            if t not in df.index:
                old.loc[k, ['status', 'outcome']] = ['done', '데이터없음']
                continue
            res = label_outcome(df, df.index.get_loc(t), cfg)
            if res is None:
                continue
            for key, v in res.items():
                old.loc[k, key] = str(int(v)) if key == 'bars_held' else str(rnd(v, 4))
            old.loc[k, ['status', 'outcome', 'labeled_kst']] = ['done', res['outcome'], now.tz_convert(KST).strftime('%Y-%m-%d %H:%M')]
            labeled[name] += 1

    # 2) 새 신호 찾기 (조건식마다)
    hist = {name: {} for name in sets}
    known = {name: set(lg['id']) for name, lg in logs.items()}
    for name, lg in logs.items():
        for _, r in lg.iterrows():
            hist[name].setdefault(r['coin'], []).append((pd.Timestamp(r['bar_utc'], tz='UTC'), r['type']))
    new_rows = {name: [] for name in sets}
    charts = 0
    K, CD = cfg['SCAN_LAST_BARS'], pd.Timedelta(minutes=15 * cfg['COOLDOWN_BARS'])
    for m in cands:
        df = frames.get(m)
        if df is None:
            continue
        fcache = {}
        for name, d in sets.items():
            P, ON = d['P'], d['ON']
            active = [k for k, v in ON.items() if v]
            hard = [k for k in ('turnover', 'range24') if k in active]
            try:
                wk = tuple(P[k] for k in WINDOW_KEYS)
                if wk not in fcache:
                    fcache[wk] = build_features(df, P)
                f = fcache[wk]
                cm = {k: signal_mask(f, P, {k: True}) for k in active}
                for i in range(f['n'] - K, f['n']):
                    passed = [k for k in active if cm[k][i]]
                    failed = [k for k in active if not cm[k][i]]
                    if not failed:
                        kind = 'SIGNAL'
                    elif cfg['NEAR_ENABLED'] and len(failed) <= cfg['NEAR_MAX_FAILED'] and all(cm[h][i] for h in hard):
                        kind = 'NEAR'
                    else:
                        continue
                    t = df.index[i]
                    rid = f"{m}|{t.strftime('%Y%m%d%H%M')}"
                    if rid in known[name]:
                        continue
                    if any(pd.Timedelta(0) < (t - bt) < CD and (kind == 'NEAR' or kd == 'SIGNAL') for bt, kd in hist[name].get(m, [])):
                        continue
                    rec = make_record(kind, m, f, i, t, passed, failed, name)
                    if kind == 'SIGNAL' or cfg['SAVE_CHART_FOR_NEAR']:
                        tag = '' if kind == 'SIGNAL' else f'_{name}'      # SIGNAL 차트는 조건식끼리 같은 파일을 같이 씀
                        fn = f"{t.tz_convert(KST).strftime('%Y%m%d_%H%M')}_{m}_{kind}{tag}.png"
                        fpath = os.path.join(args.chart_dir, fn)
                        if os.path.exists(fpath):
                            rec['chart'] = f'charts/{fn}'
                        elif charts < cfg['MAX_CHARTS_PER_RUN']:
                            try:
                                info = (f"turnover24 {f['turn24'][i]:,.0f}M  range24 {f['range24'][i]*100:.1f}%  RSI {f['rsi'][i]:.1f} "
                                        f"(peak {f['rsi_pk'][i]:.0f} / trough {f['rsi_tr'][i]:.0f})\n"
                                        f"pullback {f['pb'][i]*100:.1f}%  spanB dist {rec['spanb_dist_pct']}%  set {name}  failed: {','.join(failed) or '-'}")
                                make_chart(df, f, i, fpath, f"{m} | {t.tz_convert(KST):%Y-%m-%d %H:%M} KST | {kind}", info, cfg)
                                rec['chart'] = f'charts/{fn}'
                                charts += 1
                            except Exception as ex:
                                print(f'  차트 실패 {m}: {ex}')
                    new_rows[name].append(rec); known[name].add(rid)
                    hist[name].setdefault(m, []).append((t, kind))
                    print(f'  [{name}] {kind}: {m} {rec["bar_kst"]} 가격 {rec["close"]} 실패조건 [{rec["failed"]}]')
            except Exception as ex:
                errors += 1
                print(f'  [{name}] {m} 계산 실패: {ex}')

    runrows = []
    for name, old in logs.items():
        nr = new_rows[name]
        out = pd.concat([old, pd.DataFrame(nr, columns=COLS)], ignore_index=True) if nr else old
        out.to_csv(sig_path(name), index=False, encoding='utf-8-sig')
        n_sig = sum(r['type'] == 'SIGNAL' for r in nr)
        runrows.append({'run_kst': now.tz_convert(KST).strftime('%Y-%m-%d %H:%M'), 'set': name, 'scanned': len(frames),
                        'new_signal': n_sig, 'new_near': len(nr) - n_sig, 'labeled': labeled[name], 'errors': errors})
        print(f'[{name}] 완료: 새 SIGNAL {n_sig}, 새 NEAR {len(nr) - n_sig}, 결과 채움 {labeled[name]}, 오류 {errors}')
    runlog = pd.DataFrame(runrows)
    if os.path.exists(log_path):
        runlog = pd.concat([pd.read_csv(log_path, encoding='utf-8-sig'), runlog], ignore_index=True).tail(3000)
    runlog.to_csv(log_path, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
