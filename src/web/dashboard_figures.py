"""Plotly figure builders for the dashboard: hourly profile charts, the DAM/RTM/Spread
detail view, forecast charts, and the rolling hourly heatmap tables. Each function returns
a go.Figure; generar_web.py wires them into the page's tabs."""
import math

import pandas as pd
import plotly.colors as pcolors
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard_data import (
    DAY_OPTION_STRS, DAY_OPTIONS, DEFAULT_ZONE, SELECTABLE_DATE_STRS, TABLE_DAYS,
    dam, default_date_idx, default_idx, rtm, table_start_date, today_date, zones,
)
from theme import (
    COLORS, PRICE_TABLE_NEGATIVE, PROFILE_HEIGHT, SPREAD_TABLE, SPREAD_HEIGHT,
    TABLE_BUCKET_SIZE, TABLE_ROW_HEIGHT, TIER_COLORS,
)


def hour_xaxis(**extra):
    base = dict(dtick=1, range=[0.5, 24.5])
    base.update(extra)
    return base


def _reference_series(df, dates, value_col, date):
    """The three reference series every 'hourly profile' chart plots for a given day: the day
    itself, the day before it, and the trailing 7-day average leading up to it (all sorted by
    hour). Shared by build_hourly_fig, build_wide_hourly_fig, and build_weather_grid_figs,
    which otherwise differ too much in trace styling (marker size, fill, legend grouping) to
    also unify into one function.

    `dates` is df's timestamp column already reduced to plain dates (pass df[col].dt.date).
    It's a parameter rather than computed here because every caller loops this over all 31
    DAY_OPTIONS with the same df: .dt.date materializes a full object-dtype column, and doing
    it 4x per call inside those loops was the single most expensive thing in the page build."""
    prev_date = date - pd.Timedelta(days=1)
    day_z = df[dates == date].sort_values('hour')
    prev_z = df[dates == prev_date].sort_values('hour')
    week_start = date - pd.Timedelta(days=6)
    avg_window = df[(dates > week_start) & (dates <= date)]
    avg_z = avg_window.groupby('hour')[value_col].mean().reset_index().sort_values('hour')
    return day_z, prev_z, avg_z, prev_date


def _plain(values, digits=None):
    """A trace array as a plain JSON-able list: None for NaN, numpy scalars unwrapped, numbers
    rounded to `digits` (every hover on these charts shows at most one decimal)."""
    out = []
    for v in (values if values is not None else []):
        if hasattr(v, 'item'):
            v = v.item()
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(None)
        elif digits is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(round(v, digits))
        else:
            out.append(v)
    return out


def compact_combos(fig, traces_per_combo, n_extra=0):
    """Shrink a figure built the 'one hidden trace group per (zone, day)' way -- every builder
    here that follows the Day picker -- down to the single group that starts visible, and
    return every group's data as [[x, y, name(, bar colors(, bar base))] per trace] per combination, in the
    same order the page's JS indexes them (zone-major, then day). The page swaps a combination
    in with Plotly.restyle (showCombo) instead of toggling visibility across hundreds of
    pre-built traces: each trace's styling is written once instead of once per day, which was
    most of index.html's weight. n_extra trailing traces that aren't part of any group (the
    compact_zones 'dynamic' placeholders) are kept as they are.

    To keep the payload small: y is rounded to one decimal (what every hover and label shows;
    rounding to two and then displaying one flips values like 41.649 to 41.7), and an x that is
    just hours 1..n -- nearly all of them -- is stored as 0 for the JS to rebuild."""
    data = list(fig.data)
    body = data[:len(data) - n_extra]
    groups = [body[i:i + traces_per_combo] for i in range(0, len(body), traces_per_combo)]
    shown = next((i for i, g in enumerate(groups) if g[0].visible is not False), 0)

    def pack(t):
        x, y = _plain(t.x), _plain(t.y, 1)
        entry = [0 if x == list(range(1, len(y) + 1)) and x else x, y, t.name]
        colors = t.marker.color if 'marker' in t else None
        base = t.base if 'base' in t else None  # a floating bar's bottoms (Spread's 7-day range)
        if isinstance(colors, (list, tuple)) or isinstance(base, (list, tuple)):
            entry.append(list(colors) if isinstance(colors, (list, tuple)) else None)
        if isinstance(base, (list, tuple)):
            entry.append(_plain(base, 1))
        return entry

    combos = [[pack(t) for t in g] for g in groups]
    fig.data = tuple(groups[shown]) + tuple(data[len(body):])
    return combos


def discrete_colorscale(zmin, zmax, palette, bucket_size=TABLE_BUCKET_SIZE):
    """Build a stepped (non-gradient) Plotly colorscale: one flat color per $bucket_size band."""
    n_buckets = max(1, math.ceil((zmax - zmin) / bucket_size))
    fractions = [i / max(n_buckets - 1, 1) for i in range(n_buckets)]
    colors = pcolors.sample_colorscale(palette, fractions)
    scale = []
    for i, color in enumerate(colors):
        scale.append([i / n_buckets, color])
        scale.append([(i + 1) / n_buckets, color])
    return scale


def price_table_colorscale(table):
    """A DAM/RTM table scale from a theme.PRICE_TABLES entry: one flat colour per band of its
    edges, negative prices in PRICE_TABLE_NEGATIVE and the rest stepping through its colors.
    Returns the Heatmap settings: colorscale, zmin, zmax, cell text colour and colorbar ticks
    at the band edges."""
    edges = table['edges']
    zmin, zmax = edges[0], edges[-1]
    n_positive = len(edges) - 2  # bands from 0 up
    colors = [PRICE_TABLE_NEGATIVE] + pcolors.sample_colorscale(
        table['colors'], [i / (n_positive - 1) for i in range(n_positive)])
    scale = []
    for color, lo, hi in zip(colors, edges[:-1], edges[1:]):
        scale.append([(lo - zmin) / (zmax - zmin), color])
        scale.append([(hi - zmin) / (zmax - zmin), color])
    ticks = edges[1:-1]
    labels = [f'${t}' for t in ticks]
    labels[-1] += '+'
    textfont = dict(size=11, color='white') if table['white_text'] else dict(size=11)
    return dict(colorscale=scale, zmin=zmin, zmax=zmax, textfont=textfont,
                colorbar=dict(tickvals=ticks, ticktext=labels))


def _dollars(v):
    return f'-${-v}' if v < 0 else f'${v}'


def spread_table_colorscale():
    """The Spread table scale from theme.SPREAD_TABLE: one flat colour per band of its edges,
    reds below zero (darkest at the far end) and greens above. Returns the Heatmap settings:
    colorscale, zmin, zmax and colorbar ticks at the band edges."""
    edges = SPREAD_TABLE['edges']
    zmin, zmax = edges[0], edges[-1]
    n_side = (len(edges) - 1) // 2
    lo, hi = SPREAD_TABLE['palette_range']
    shades = [lo + (hi - lo) * i / (n_side - 1) for i in range(n_side)]  # light -> dark
    colors = (list(reversed(pcolors.sample_colorscale(SPREAD_TABLE['negative'], shades)))
              + pcolors.sample_colorscale(SPREAD_TABLE['positive'], shades))
    scale = []
    for color, a, b in zip(colors, edges[:-1], edges[1:]):
        scale.append([(a - zmin) / (zmax - zmin), color])
        scale.append([(b - zmin) / (zmax - zmin), color])
    ticks = edges[1:-1]
    labels = [_dollars(t) for t in ticks]
    labels[0], labels[-1] = labels[0] + ' or less', labels[-1] + '+'
    return dict(colorscale=scale, zmin=zmin, zmax=zmax, colorbar=dict(tickvals=ticks, ticktext=labels))


PRICE_VIEW_TRACES = 5  # traces per day in build_hourly_fig(price_view=True); see _price_view_traces


def _price_view_traces(low, high, prev, day, prev_name, day_name, visible, colors):
    """The DAM/RTM profile for one day, from plain 24-hour lists (None = no data), in this order:
    1-2. the 7 days before the day, each hour's min and max, as a shaded band;
    3.   the day before (dashed);
    4.   the day itself;
    5.   the day's most expensive and cheapest hour, labelled with their price.
    The page's JS (showCompactZone in dashboard.js) builds the same 5 traces for the zones
    that aren't pre-drawn, so keep the two in step. Empty lists give the empty placeholders.
    colors is a theme.PRICE_VIEW_COLORS entry."""
    hours = list(range(1, 25)) if day or low else []
    known = [(v, h) for h, v in zip(hours, day) if v is not None]
    extremes = [max(known), min(known)] if known else []  # (price, hour) of the max, then the min
    return [
        go.Scatter(x=hours, y=low, name='7d low', mode='lines', line=dict(width=0),
                   showlegend=False, visible=visible, hovertemplate='7d low: %{y:.1f}<extra></extra>'),
        go.Scatter(x=hours, y=high, name='Last 7 days range', mode='lines', line=dict(width=0),
                   fill='tonexty', fillcolor=colors['band'], visible=visible,
                   hovertemplate='7d high: %{y:.1f}<extra></extra>'),
        go.Scatter(x=hours, y=prev, name=prev_name, mode='lines+markers',
                   line=dict(color=colors['prev'], dash='dash'),
                   marker=dict(size=7, color=colors['prev'], line=dict(width=1.5, color=COLORS['ring'])),
                   visible=visible),
        go.Scatter(x=hours, y=day, name=day_name, mode='lines+markers',
                   line=dict(color=colors['day'], width=3),
                   marker=dict(size=8, line=dict(width=2, color=COLORS['ring'])), visible=visible),
        go.Scatter(x=[h for _, h in extremes], y=[v for v, _ in extremes], name='Day max / min',
                   mode='markers+text', texttemplate='$%{y:.1f}', textposition=['top center', 'bottom center'],
                   textfont=dict(size=12, color=colors['day']),
                   marker=dict(size=14, color='rgba(0,0,0,0)', line=dict(width=2, color=colors['day'])),
                   showlegend=False, hoverinfo='skip', visible=visible),
    ]


def _hour_list(day_df, value_col):
    """A day's rows as a plain 24-hour list, None where an hour is missing."""
    s = day_df.set_index('hour')[value_col].reindex(range(1, 25))
    return [None if pd.isna(v) else float(v) for v in s]


def build_hourly_fig(df, label, location_col='location', value_col='lmp', y_axis_title='Price ($/MWh)',
                      zones_list=None, default_zone_idx=None, polished=False, default_day_idx=None,
                      compact_zones=False, context=False, unit=None, price_view=None):
    """One zone-selector + the shared 'Day' selector both drive trace visibility via JS.
    location_col/value_col let this be reused for non-price datasets (e.g. Wind Forecast's
    'zone'/'generation_forecast') without duplicating the trace-building logic.
    polished=True opts into the refreshed mark/hover treatment (bigger ringed markers, a
    soft fill under the 'Today' line, unified crosshair hover) -- kept opt-in so tabs can
    pick it up one at a time instead of every build_hourly_fig call changing at once.
    default_day_idx overrides which DAY_OPTIONS entry starts visible (Wind Forecast opens on
    tomorrow; everything else defaults to today).
    compact_zones=True only pre-bakes the default zone's traces (still one hidden trace set
    per day, toggled instantly) and appends 3 empty 'dynamic' placeholder traces that the
    page's JS fills in on demand -- via zone_hourly_data()'s compact {zone: {date: [24]}} data
    -- when a non-default zone is picked, instead of pre-baking every zone x day combination.
    Cuts this figure's embedded data by roughly (zones - 1) / zones.
    context=True adds the 7-day range band and the hour-to-hour ramp panel (as in
    build_wide_hourly_fig); unit labels the ramp axis. Not with compact_zones: its JS-filled
    placeholder traces only know the 3 reference lines.
    price_view (DAM and RTM: a theme.PRICE_VIEW_COLORS entry) draws _price_view_traces instead: the 7-day min-max band in
    place of the 7d-average line, plus the day's max and min labelled. compact_zones needs it:
    its placeholders are the price_view traces, which the JS fills in."""
    assert not (context and compact_zones), 'context traces are not supported with compact_zones'
    assert price_view or not compact_zones, 'compact_zones placeholders are the price_view traces'
    zones_list = zones_list if zones_list is not None else zones
    default_zone_idx = default_zone_idx if default_zone_idx is not None else default_idx
    default_day_idx = default_day_idx if default_day_idx is not None else default_date_idx

    baked_zones = [zones_list[default_zone_idx]] if compact_zones else zones_list

    fig = go.Figure()
    for zi, zone in enumerate(baked_zones):
        df_zone = df[df[location_col] == zone]
        if context:
            df_zone = _with_ramp(df_zone, 'interval_start_local', value_col)
        zone_dates = df_zone['interval_start_local'].dt.date
        for di, date in enumerate(DAY_OPTIONS):
            visible = di == default_day_idx if compact_zones else (zi == default_zone_idx and di == default_day_idx)
            day_z, prev_z, avg_z, prev_date = _reference_series(df_zone, zone_dates, value_col, date)
            if price_view:
                rng = _week_range(df_zone, zone_dates, value_col, date)
                low = [None if pd.isna(v) else float(v) for v in rng['min']]
                high = [None if pd.isna(v) else float(v) for v in rng['max']]
                fig.add_traces(_price_view_traces(low, high, _hour_list(prev_z, value_col),
                                                  _hour_list(day_z, value_col), str(prev_date), str(date), visible,
                                                  price_view))
                continue
            if context:
                fig.add_traces(_range_band_traces(df_zone, zone_dates, value_col, date, visible, zone))

            fig.add_trace(go.Scatter(
                x=avg_z['hour'], y=avg_z[value_col], name='7d Average', mode='lines',
                line=dict(color=COLORS['avg'] if polished else COLORS['avg_legacy'], dash='dot', width=1.5 if polished else 2),
                visible=visible, legendgroup=zone
            ))
            fig.add_trace(go.Scatter(
                x=prev_z['hour'], y=prev_z[value_col], name=str(prev_date), mode='lines+markers',
                line=dict(color=COLORS['prev_day'] if polished else COLORS['prev_day_legacy'], dash='dash'),
                marker=dict(size=7, line=dict(width=1.5, color=COLORS['ring'])) if polished else {},
                visible=visible, legendgroup=zone
            ))
            fig.add_trace(go.Scatter(
                x=day_z['hour'], y=day_z[value_col], name=str(date), mode='lines+markers',
                line=dict(color=COLORS['dam'], width=3),
                marker=dict(size=8, line=dict(width=2, color=COLORS['ring'])) if polished else {},
                fill='tozeroy' if polished else None, fillcolor='rgba(52,152,219,0.08)' if polished else None,
                visible=visible, legendgroup=zone
            ))
            if context:
                fig.add_trace(_ramp_bar_trace(day_z, value_col, visible, zone))

    if compact_zones:
        # The same 5 traces, empty and hidden until the page's JS (applyFigSelection ->
        # showCompactZone) fills them in for whichever non-default zone is selected.
        fig.add_traces(_price_view_traces([], [], [], [], '', '', visible=False, colors=price_view))

    xaxis = hour_xaxis()
    if polished:
        xaxis.update(showspikes=True, spikemode='across', spikesnap='cursor',
                      spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'],
                      gridcolor=COLORS['grid'])

    # polished tabs drop the in-canvas title: it only repeated the section heading and the
    # zone/day selectors above the chart, and removing it reclaims top margin for the plot.
    title = None if polished else f'{label} - Hourly Profile - {zones_list[default_zone_idx]} ({DAY_OPTION_STRS[default_day_idx]})'

    yaxis = dict(gridcolor=COLORS['grid'], hoverformat='.1f') if polished else dict(hoverformat='.1f')

    fig.update_layout(
        template='plotly_dark',
        title=title,
        legend=dict(orientation='v', yanchor='middle', y=0.5, xanchor='left', x=1.02),
        xaxis_title='Hour', yaxis_title=y_axis_title,
        xaxis=xaxis,
        yaxis=yaxis,
        hovermode='x unified' if polished else 'closest',
        margin=dict(t=30, b=60, r=140) if polished else dict(t=60, b=60, r=140),
        height=PROFILE_HEIGHT if polished else 500
    )
    if context:
        _ramp_panel_layout(fig, unit or '')
    return fig


SPREAD_TRACES = 4  # traces per day in build_spread_detail_fig; see _spread_traces


def _spread_traces(dam_day, rtm_day, low, high, visible):
    """The Spread chart for one day, from plain 24-hour lists (None = no data), in this order:
    1-2. DAM and RTM prices (top panel);
    3.   each hour's spread min-max over the 7 days before, as a wide faint bar from min to max
         (bottom panel). Starts hidden ('legendonly'): its legend entry turns it on, and the
         spread axis then stretches to fit it;
    4.   the spread DAM - RTM as narrower bars on top of it, green above zero and red below.
    The page's JS (showCompactSpreadZone in dashboard.js) builds the same 4 traces for the
    zones that aren't pre-drawn, so keep the two in step. Empty lists give the placeholders."""
    hours = list(range(1, 25)) if dam_day or rtm_day else []
    spread = [None if d is None or r is None else d - r for d, r in zip(dam_day, rtm_day)]
    colors = [COLORS['muted'] if v is None else COLORS['positive'] if v >= 0 else COLORS['negative'] for v in spread]
    span = [None if lo is None or hi is None else hi - lo for lo, hi in zip(low, high)]
    marker = dict(size=7, line=dict(width=1.5, color=COLORS['ring']))
    return [
        go.Scatter(x=hours, y=dam_day, name='DAM', mode='lines+markers', line=dict(color=COLORS['dam'], width=2.5),
                   marker=marker, visible=visible, xaxis='x', yaxis='y'),
        go.Scatter(x=hours, y=rtm_day, name='RTM', mode='lines+markers', line=dict(color=COLORS['rtm'], width=2.5),
                   marker=marker, visible=visible, xaxis='x', yaxis='y'),
        go.Bar(x=hours, y=span, base=low, name='Spread, last 7 days range', width=0.75,
               marker=dict(color='rgba(255,255,255,0.09)', cornerradius=3), hoverinfo='skip',
               visible='legendonly' if visible else False, xaxis='x2', yaxis='y2'),
        go.Bar(x=hours, y=spread, name='Spread', width=0.45, marker=dict(color=colors, cornerradius=3),
               showlegend=False, visible=visible, xaxis='x2', yaxis='y2',
               hovertemplate='Spread: %{y:+.1f}<extra></extra>'),
    ]


def _spread_lists(dam_zone, rtm_zone, dam_dates, rtm_dates, date):
    """One zone's DAM and RTM for `date` as 24-hour lists, plus each hour's spread min and max
    over the 7 days before it."""
    dam_day = _hour_list(dam_zone[dam_dates == date], 'lmp')
    rtm_day = _hour_list(rtm_zone[rtm_dates == date], 'lmp')
    week_start = date - pd.Timedelta(days=7)
    d = dam_zone[(dam_dates >= week_start) & (dam_dates < date)]
    r = rtm_zone[(rtm_dates >= week_start) & (rtm_dates < date)]
    week = d.merge(r, on=['interval_start_local', 'hour'], suffixes=('_dam', '_rtm'))
    week['spread'] = week['lmp_dam'] - week['lmp_rtm']
    rng = week.groupby('hour')['spread'].agg(['min', 'max']).reindex(range(1, 25))
    to_list = lambda s: [None if pd.isna(v) else float(v) for v in s]  # noqa: E731
    return dam_day, rtm_day, to_list(rng['min']), to_list(rng['max'])


def build_spread_detail_fig(polished=False, compact_zones=False):
    """Two stacked panels sharing the hour axis: DAM vs RTM on top, the spread below as bars
    with the last 7 days' range per hour (see _spread_traces). The page's JS adds the day's
    summary line and shades the hours RT hasn't reached yet (decorateSpread in dashboard.js).
    polished=True drops the in-canvas title (the section heading says it) and turns on the
    unified crosshair hover.
    compact_zones=True mirrors build_hourly_fig's: only the default zone's days are pre-baked,
    plus SPREAD_TRACES empty placeholders that the page's JS fills in for any other zone. It
    derives the spread from the DAM/RTM compact data the DAM and RTM tabs already embed."""
    baked_zones = [DEFAULT_ZONE] if compact_zones else zones
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.12,
        subplot_titles=('DAM vs RTM  ($/MWh)', 'Spread = DAM − RTM  ·  green: DAM above RT, red: below')
    )
    for ann in fig.layout.annotations:  # the two panel titles: small, grey, left-aligned
        ann.update(x=0, xanchor='left', font=dict(size=12, color='#9aa0a6'))
    for zi, zone in enumerate(baked_zones):
        dam_zone = dam[dam['location'] == zone]
        rtm_zone = rtm[rtm['location'] == zone]
        dam_dates, rtm_dates = dam_zone['interval_start_local'].dt.date, rtm_zone['interval_start_local'].dt.date
        for di, date in enumerate(DAY_OPTIONS):
            visible = di == default_date_idx if compact_zones else (zi == default_idx and di == default_date_idx)
            fig.add_traces(_spread_traces(*_spread_lists(dam_zone, rtm_zone, dam_dates, rtm_dates, date), visible))
    if compact_zones:
        fig.add_traces(_spread_traces([], [], [], [], visible=False))

    title = None if polished else f'Spread (DAM - RTM) - {DEFAULT_ZONE} ({DAY_OPTION_STRS[default_date_idx]})'
    fig.update_layout(
        template='plotly_dark',
        title=title,
        legend=dict(orientation='v', yanchor='top', y=1, xanchor='left', x=1.02),
        hovermode='x unified' if polished else 'closest',
        margin=dict(t=30, b=40, r=180) if polished else dict(t=60, b=40, r=180),
        height=SPREAD_HEIGHT if polished else 650,
        barmode='overlay',  # the day's spread bar sits on top of its 7-day range bar
    )
    row_xaxis = hour_xaxis()
    if polished:
        row_xaxis.update(showspikes=True, spikemode='across', spikesnap='cursor',
                          spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'], gridcolor=COLORS['grid'])
    fig.update_xaxes(row=1, col=1, **row_xaxis)
    fig.update_xaxes(title_text='Hour', row=2, col=1, **row_xaxis)

    row1_yaxis = dict(title_text='Price', hoverformat='.1f')
    row2_yaxis = dict(title_text='Spread', hoverformat='+.1f', zeroline=False)
    if polished:
        row1_yaxis['gridcolor'] = row2_yaxis['gridcolor'] = COLORS['grid']
    fig.update_yaxes(row=1, col=1, **row1_yaxis)
    fig.update_yaxes(row=2, col=1, **row2_yaxis)
    fig.add_hline(y=0, line_color=COLORS['muted'], line_width=1, row=2, col=1)
    return fig


def forecast_band(forecast_df, meta):
    """(low, high, legend name) for the forecast band: P10-P90 when present, else +/-MAE."""
    if {'p10', 'p90'} <= set(forecast_df.columns) and forecast_df['p10'].notna().any():
        return forecast_df['p10'], forecast_df['p90'], 'P10-P90'
    hourly_mae = (meta.get('backtest') or {}).get('hourly_mae') or {}
    band_err = forecast_df['hour'].map(lambda h: hourly_mae.get(str(h))).astype(float)
    return forecast_df['predicted_lmp'] - band_err, forecast_df['predicted_lmp'] + band_err, 'Error range (±MAE)'


def build_forecast_fig(forecast_df, meta, series_label='DAM'):
    """Tomorrow's predicted DAM/RTM/Spread curve for one zone, with the closest historical
    'similar day' (by forecasted load/wind/weather) plotted as a dashed reference, and the
    hour we're most confident in (lowest historical backtest error) marked on the axis.
    Same ringed-marker/crosshair/unified-hover/no-title treatment as the rest of the site
    (see build_hourly_fig's polished=True) -- the outer <h2> in the forecast tab already
    carries the title.

    Trace order is fixed (Similar #1, Similar #2, band low, band high, Predicted, Actual):
    applyForecastDate in the page JS restyles by index to show an archived day."""
    is_spread = series_label == 'Spread'
    ring_marker = dict(size=7, line=dict(width=1.5, color=COLORS['ring']))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=forecast_df['hour'], y=forecast_df['analog_lmp'],
        name=f"Similar #1 ({meta.get('analog_date')})", mode='lines+markers',
        line=dict(color=COLORS['avg_legacy'], dash='dash', width=2.5), marker=ring_marker
    ))
    analog_2 = forecast_df['analog_lmp_2'] if 'analog_lmp_2' in forecast_df.columns else [None] * len(forecast_df)
    fig.add_trace(go.Scatter(
        x=forecast_df['hour'], y=analog_2,
        name=f"Similar #2 ({meta.get('analog_date_2')})", mode='lines+markers',
        line=dict(color=COLORS['muted'], dash='dot', width=2.5), marker=ring_marker
    ))

    # Band: the model's own P10-P90 (forecast_common.QUANTILES, two boosters on the pinball
    # loss) -- asymmetric on purpose, RT's risk is one-sided. Forecasts archived before the
    # quantiles existed fall back to predicted +/- the backtest's per-hour MAE.
    lo, hi, band_name = forecast_band(forecast_df, meta)
    fig.add_trace(go.Scatter(
        x=forecast_df['hour'], y=lo, mode='lines',
        line=dict(width=0), hoverinfo='skip', showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df['hour'], y=hi, mode='lines',
        line=dict(width=0), fill='tonexty', fillcolor='rgba(155,89,182,0.18)',
        hoverinfo='skip', name=band_name
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df['hour'], y=forecast_df['predicted_lmp'],
        name='Predicted', mode='lines+markers',
        line=dict(color=COLORS['predicted'], width=3), marker=dict(size=8, line=dict(width=2, color=COLORS['ring']))
    ))
    # Empty for the live (tomorrow) forecast; filled in by the page JS for archived days.
    fig.add_trace(go.Scatter(
        x=forecast_df['hour'], y=[None] * len(forecast_df),
        name='Actual', mode='lines+markers', showlegend=False,
        line=dict(color='#eee' if is_spread else COLORS['dam'], width=2, dash='dash' if is_spread else None), marker=ring_marker
    ))
    if is_spread:
        fig.add_hline(y=0, line_color=COLORS['muted'], line_width=1)

    recommended = meta.get('recommended_hour')
    if recommended and recommended.get('hour'):
        fig.add_vline(
            x=recommended['hour'], line_color=COLORS['positive'], line_width=1, line_dash='dot',
            annotation_text=f"Most confident: hour {recommended['hour']}",
            annotation_position='top', annotation_font_color=COLORS['positive']
        )

    fig.update_layout(
        template='plotly_dark',
        title=None,
        legend=dict(orientation='v', yanchor='middle', y=0.5, xanchor='left', x=1.02),
        xaxis_title='Hour', yaxis_title=f"{'DART' if is_spread else 'Price'} ($/MWh)",
        xaxis=hour_xaxis(showspikes=True, spikemode='across', spikesnap='cursor',
                          spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'], gridcolor=COLORS['grid']),
        yaxis=dict(gridcolor=COLORS['grid'], hoverformat='.1f'),
        hovermode='x unified',
        margin=dict(t=30, b=60, r=140),
        height=PROFILE_HEIGHT
    )
    return fig



def build_signal_bars(sig, forecast):
    """The Spread Signal as one bar per hour: height = the DART point forecast ($/MWh, from
    predict_spread.py's regression), labelled with its value; color = the call (green DART > 0,
    red DART < 0, full tone high / faded medium, grey = no call). A red bar pointing up means
    the point forecast is slightly positive but calls like this one have paid on the negative
    side. Trace order is fixed for applySignalDate: 0 bars, 1 outcome marks."""
    hours = list(sig['hour'])
    fc = dict(zip(forecast['hour'], forecast['predicted_lmp'])) if forecast is not None else {}
    y = [fc.get(h) for h in hours]
    rated = sig['tier'] != 'low'
    colors = [TIER_COLORS.get((c, t), TIER_COLORS['none']) for c, t in zip(sig['call'], sig['tier'])]
    labels = [f"{v:+.1f}" if v is not None and pd.notna(v) else '' for v in y]
    hover = [f"HE{h}: DART fc ${v:+.1f} · " + (f"{c} · {t} · hit {conf:.0f}% · edge ${e:.1f}/h" if r else 'no call')
             for h, v, c, t, conf, e, r in zip(hours, [v if v is not None and pd.notna(v) else 0 for v in y], sig['call'], sig['tier'],
                                                sig['confidence'].fillna(0), sig['edge'].fillna(0), rated)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=hours, y=y, marker=dict(color=colors, line=dict(width=0)), text=labels,
                         textposition='outside', textfont=dict(size=11, color='#ccc'), cliponaxis=False,
                         hovertext=hover, hoverinfo='text', name='DART forecast'))
    fig.add_trace(go.Scatter(x=[], y=[], mode='text', textfont=dict(size=14), hoverinfo='skip', showlegend=False, name='Outcome'))
    top = max(5.0, max((abs(v) for v in y if v is not None and pd.notna(v)), default=5.0) * 1.35)
    fig.update_layout(
        template='plotly_dark', title=None, height=340, showlegend=False, bargap=0.25,
        margin=dict(t=20, b=50, r=20, l=60),
        xaxis=hour_xaxis(title='Hour ending', gridcolor=COLORS['grid']),
        yaxis=dict(title='DART forecast $/MWh', range=[-top, top], gridcolor=COLORS['grid'],
                   zeroline=True, zerolinecolor='#888', zerolinewidth=1),
    )
    return fig


def build_analog_comparison_fig(meta):
    """'Why this day?' as a dumbbell chart instead of a wide table: one row per analog-search
    variable, each plotted as tomorrow's forecast expressed as a % difference from that
    analog day's actual value (0% = exact match), with a stem back to the zero line. % is the
    one unit every variable (MW, degC, mm, W/m2...) can share on one axis without a table's
    column-per-unit sprawl. Marker size carries ANALOG_FEATURE_WEIGHTS -- the variables that
    actually drove the similarity search stand out -- and rows are sorted the same way, most
    heavily-weighted at top. A variable whose analog value is exactly 0 (e.g. no rain that
    day) has no defined % difference and is skipped for that day, same as the table it
    replaces did via 'n/a'. Returns None if there's nothing to compare (no analog found)."""
    rows = meta.get('analog_comparison') or []
    if not rows:
        return None
    rows_2 = meta.get('analog_comparison_2') or []
    order = sorted(range(len(rows)), key=lambda i: -rows[i].get('weight', 1))
    AXIS_LIMIT = 50  # a variable that swings further than this (e.g. rain forecast going to/from
    # near-zero, which blows up a % difference) gets pinned to the edge instead of stretching
    # the whole chart's scale to fit one outlier -- the arrow marker + hover note say so.

    def pct(row):
        return None if row['analog'] == 0 else (row['target'] - row['analog']) / row['analog'] * 100

    def series(rows_ordered):
        # Literal unicode (·, ±), not &middot;/&plusmn; -- Plotly hover text only understands
        # a small fixed set of real HTML tags (<br>, <b>, <i>, ...), not named entities, so
        # those would print as literal "&middot;" in the popup instead of being decoded.
        stem_x, stem_y = [], []
        dot_x, dot_y, dot_size, dot_symbol, hover = [], [], [], [], []
        for i in order:
            r = rows_ordered[i]
            p = pct(r)
            if p is None:
                continue
            clamped = max(-AXIS_LIMIT, min(AXIS_LIMIT, p))
            overflow = clamped != p
            stem_x += [0, clamped, None]
            stem_y += [r['label'], r['label'], None]
            dot_x.append(clamped)
            dot_y.append(r['label'])
            dot_size.append(8 + 6 * (r.get('weight', 1) - 1))
            dot_symbol.append(('triangle-right' if p > 0 else 'triangle-left') if overflow else 'circle')
            note = f" (chart capped at ±{AXIS_LIMIT}%)" if overflow else ""
            hover.append(f"{r['target']:.1f} {r['unit']} vs {r['analog']:.1f} {r['unit']} · weight {r.get('weight', 1):g}x"
                         f"<br>{p:+.0f}% vs analog{note}")
        return stem_x, stem_y, dot_x, dot_y, dot_size, dot_symbol, hover

    fig = go.Figure()
    fig.add_vline(x=0, line_color=COLORS['muted'], line_width=1)

    stem_x, stem_y, dot_x, dot_y, dot_size, dot_symbol, hover = series(rows)
    fig.add_trace(go.Scatter(x=stem_x, y=stem_y, mode='lines', line=dict(color=COLORS['muted'], width=1.5),
                              hoverinfo='skip', showlegend=False))
    fig.add_trace(go.Scatter(
        x=dot_x, y=dot_y, mode='markers', name=f"Similar #1 ({meta.get('analog_date')})",
        marker=dict(size=dot_size, symbol=dot_symbol, color=COLORS['avg_legacy'], line=dict(width=1.5, color=COLORS['ring'])),
        customdata=hover, hovertemplate='%{y}<br>%{customdata}<extra></extra>'
    ))

    if rows_2:
        stem_x2, stem_y2, dot_x2, dot_y2, dot_size2, dot_symbol2, hover2 = series(rows_2)
        symbol2 = [(s + '-open' if s != 'circle' else 'diamond') for s in dot_symbol2]
        fig.add_trace(go.Scatter(x=stem_x2, y=stem_y2, mode='lines', line=dict(color=COLORS['muted'], width=1, dash='dot'),
                                  hoverinfo='skip', showlegend=False))
        fig.add_trace(go.Scatter(
            x=dot_x2, y=dot_y2, mode='markers', name=f"Similar #2 ({meta.get('analog_date_2')})",
            marker=dict(size=[max(4, s - 3) for s in dot_size2], symbol=symbol2, color=COLORS['muted'],
                        line=dict(width=1.5, color=COLORS['ring'])),
            customdata=hover2, hovertemplate='%{y}<br>%{customdata}<extra></extra>'
        ))

    fig.update_layout(
        template='plotly_dark', title=None,
        xaxis=dict(title="Tomorrow's forecast vs. analog day", ticksuffix='%', gridcolor=COLORS['grid'], zeroline=False,
                    range=[-AXIS_LIMIT, AXIS_LIMIT]),
        yaxis=dict(autorange='reversed', gridcolor=COLORS['grid']),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0),
        margin=dict(t=40, b=40, l=190, r=30),
        height=60 + len(rows) * 34,
    )
    return fig


# Every hourly table's colour bar: thin and short, top-aligned beside the table.
TABLE_COLORBAR = dict(thickness=12, len=0.6, y=1, yanchor='top', outlinewidth=0, tickfont=dict(size=11))


def build_table_fig(df, label, diverging=False, palette='YlOrRd', location_col='location', value_col='lmp',
                     zones_list=None, default_zone_idx=None, colorbar_title='$/MWh',
                     hover_label='Price', hover_prefix='$', hover_suffix='', polished=False, price_table=None):
    """Unaffected by the Day selector: always the rolling last TABLE_DAYS ending at today_date.
    polished=True drops the in-canvas title -- the zone dropdown already names the zone and
    the card heading above already says 'Hourly Table', so the title only repeated both.
    price_table (DAM and RTM: a theme.PRICE_TABLES entry) uses price_table_colorscale's fixed bands instead,
    and diverging=True (Spread) spread_table_colorscale's."""
    zones_list = zones_list if zones_list is not None else zones
    default_zone_idx = default_zone_idx if default_zone_idx is not None else default_idx

    df_table = df[(df['interval_start_local'].dt.date >= table_start_date) & (df['interval_start_local'].dt.date <= today_date)].copy()
    df_table['date'] = df_table['interval_start_local'].dt.date.astype(str)

    # Fixed range shared across zones (instead of auto-scaling per zone) so the same
    # color always means the same price/spread, and intensity highlights extremes.
    if price_table:
        heatmap_kwargs = price_table_colorscale(price_table)
    elif diverging:
        heatmap_kwargs = spread_table_colorscale()
    else:
        zmax = df_table[value_col].max()
        heatmap_kwargs = dict(colorscale=discrete_colorscale(0, zmax, palette), zmin=0, zmax=zmax)

    fig = go.Figure()
    for i, zone in enumerate(zones_list):
        pivot = (df_table[df_table[location_col] == zone]
                 .pivot_table(index='date', columns='hour', values=value_col, aggfunc='mean')
                 .reindex(index=SELECTABLE_DATE_STRS, columns=range(1, 25)))

        fig.add_trace(go.Heatmap(
            # Plain Python lists, not the numpy/pandas objects themselves: plotly.py encodes
            # numpy-backed numeric arrays as compact base64 ({"dtype":...,"bdata":...}) which
            # copyTableTSV (see generar_web.py) can't read directly off the rendered figure --
            # plain lists always serialize as ordinary JSON arrays.
            # Cell labels come from z itself: a separate text array repeated every value as a
            # string (and printed 'nan' in empty cells).
            z=pivot.values.tolist(), x=list(pivot.columns), y=list(pivot.index),
            texttemplate='%{z:.1f}',
            visible=(i == default_zone_idx),
            hovertemplate=f'Date %{{y}}, Hour %{{x}}<br>{hover_label}: {hover_prefix}%{{z:.1f}}{hover_suffix}<extra></extra>',
            **{'textfont': dict(size=11), **heatmap_kwargs,
               'colorbar': dict(heatmap_kwargs.get('colorbar', {}), title=colorbar_title, **TABLE_COLORBAR)}
        ))

    title = None if polished else f'{label} - Hourly Table - {zones_list[default_zone_idx]} (last {TABLE_DAYS} days)'
    layout_kwargs = dict(
        template='plotly_dark',
        title=title,
        xaxis_title='Hour', yaxis_title='Date',
        xaxis=dict(dtick=1, side='top'),
        yaxis=dict(tickmode='array', tickvals=SELECTABLE_DATE_STRS, ticktext=SELECTABLE_DATE_STRS),
        margin=dict(t=50, b=40, r=40) if polished else dict(t=90, b=40, r=40),
        height=(100 if polished else 130) + TABLE_DAYS * TABLE_ROW_HEIGHT
    )
    if polished:
        # Zone switching is driven externally (the shared day-bar selector) instead of
        # Plotly's own dropdown, so there's nothing left to wire buttons/updatemenus to.
        pass
    else:
        buttons = [
            dict(label=zone, method='update',
                 args=[{'visible': [j == i for j in range(len(zones_list))]},
                       {'title': f'{label} - Hourly Table - {zone} (last {TABLE_DAYS} days)'}])
            for i, zone in enumerate(zones_list)
        ]
        layout_kwargs['updatemenus'] = [dict(buttons=buttons, direction='down', x=1.0, y=1.12, xanchor='right', yanchor='top',
                                              active=default_zone_idx, showactive=True)]
    fig.update_layout(**layout_kwargs
    )
    return fig


RAMP_TOP_N = 3  # ramp bars drawn bright: the day's steepest hour-to-hour changes
RAMP_UP, RAMP_DOWN = (230, 126, 34), (52, 152, 219)  # orange = rising, blue = falling
CONTEXT_TRACES = 3  # what context=True adds to each (zone, day) group: 2 band traces + 1 ramp bar


def hourly_traces_per_combo(context=False):
    """Traces per (zone/variable, day) group in build_hourly_fig / build_wide_hourly_fig: the 3
    reference lines, plus the range band and ramp bars when context=True. compact_combos and
    register_fig must be given the same number."""
    return 3 + (CONTEXT_TRACES if context else 0)


def _with_ramp(df, time_col, value_col):
    """df sorted by time with a '<value_col>__ramp' column: the change from the hour before,
    across midnight too (HE1 against the day before's HE24). Pass one zone's rows at a time."""
    df = df.sort_values(time_col).copy()
    df[f'{value_col}__ramp'] = df[value_col].diff()
    return df


def _week_range(df, dates, value_col, date):
    """Each hour's min and max over the 7 days before `date` (columns 'min', 'max', index 1..24)."""
    week = df[(dates >= date - pd.Timedelta(days=7)) & (dates < date)]
    return week.groupby('hour')[value_col].agg(['min', 'max']).reindex(range(1, 25))


def _range_band_traces(df, dates, value_col, date, visible, group):
    """Each hour's min-max over the 7 days before `date`, as a filled band (2 traces): a line
    outside it is an hour unlike the past week."""
    rng = _week_range(df, dates, value_col, date)
    return [
        go.Scatter(x=list(rng.index), y=rng['min'].tolist(), mode='lines', line=dict(width=0),
                   name='7-day low', hoverinfo='skip', showlegend=False, visible=visible),
        go.Scatter(x=list(rng.index), y=rng['max'].tolist(), mode='lines', line=dict(width=0),
                   fill='tonexty', fillcolor='rgba(52,152,219,0.13)', name='Last 7 days range',
                   hoverinfo='skip', visible=visible, legendgroup=group),
    ]


def _ramp_bar_trace(day_z, value_col, visible, group):
    """Hour-to-hour change bars for the lower panel; the day's RAMP_TOP_N steepest in full colour.
    Colours travel with the combo data (compact_combos packs marker colours), so the highlight
    follows the Day bar."""
    ramp = day_z.set_index('hour')[f'{value_col}__ramp'].reindex(range(1, 25))
    top = set(ramp.abs().nlargest(RAMP_TOP_N).index)
    colors = [f"rgba({','.join(map(str, RAMP_UP if (v or 0) >= 0 else RAMP_DOWN))},{0.95 if h in top else 0.32})"
              for h, v in ramp.items()]
    return go.Bar(x=list(ramp.index), y=ramp.tolist(), name='Change vs hour before', yaxis='y2',
                  marker=dict(color=colors, line=dict(width=0)), visible=visible, legendgroup=group,
                  hovertemplate='%{y:+,.0f}')


def _ramp_panel_layout(fig, unit):
    """Lines on top, ramp bars in a short panel underneath sharing the hour axis."""
    fig.update_layout(
        height=PROFILE_HEIGHT + 150,
        yaxis=dict(domain=[0.36, 1]),
        yaxis2=dict(domain=[0, 0.26], gridcolor=COLORS['grid'], zeroline=True, zerolinecolor=COLORS['muted'],
                    title=dict(text=f'Change ({unit}/h)', font=dict(size=11)), hoverformat='+,.0f'),
        xaxis=dict(anchor='y2'),
        bargap=0.25,
    )


def build_wide_hourly_fig(df, time_col, var_map, default_var_idx, tab_label, default_day_idx=None, polished=False,
                          context=False):
    """Same 7d-avg / yesterday / today layout as build_hourly_fig, but looping over wide-format
    variables (columns, single location) instead of a 'location' column with one value column.
    Used by Weather (Open-Meteo columns) and Load Forecast (per-subzone columns).
    polished=True applies the same ringed-marker/crosshair/no-title treatment as
    build_hourly_fig(polished=True) -- minus the tozeroy fill, since zero isn't a meaningful
    baseline for most weather variables (temperature goes negative, humidity/wind don't
    have a $-style floor) the way it is for price.

    context=True (Load Forecast) answers "which hours move the most": a shaded band with each
    hour's min-max over the 7 days before the selected day (outside it = an unusual hour), and a
    lower panel of hour-to-hour change bars, the day's RAMP_TOP_N steepest in full colour. Both
    are per-combo traces, so they follow the Day bar and the zone picker like the lines do."""
    var_keys = list(var_map.keys())
    default_day_idx = default_day_idx if default_day_idx is not None else default_date_idx

    if context:
        for var in var_keys:
            df = _with_ramp(df, time_col, var)
    df_dates = df[time_col].dt.date
    fig = go.Figure()
    for vi, var in enumerate(var_keys):
        for di, date in enumerate(DAY_OPTIONS):
            visible = (vi == default_var_idx and di == default_day_idx)
            day_z, prev_z, avg_z, prev_date = _reference_series(df, df_dates, var, date)
            if context:
                fig.add_traces(_range_band_traces(df, df_dates, var, date, visible, var))

            fig.add_trace(go.Scatter(
                x=avg_z['hour'], y=avg_z[var], name='7d Average', mode='lines',
                line=dict(color=COLORS['avg'] if polished else COLORS['avg_legacy'], dash='dot', width=1.5 if polished else 2),
                visible=visible, legendgroup=var
            ))
            fig.add_trace(go.Scatter(
                x=prev_z['hour'], y=prev_z[var], name=str(prev_date), mode='lines+markers',
                line=dict(color=COLORS['prev_day'] if polished else COLORS['prev_day_legacy'], dash='dash'),
                marker=dict(size=7, line=dict(width=1.5, color=COLORS['ring'])) if polished else {},
                visible=visible, legendgroup=var
            ))
            fig.add_trace(go.Scatter(
                x=day_z['hour'], y=day_z[var], name=str(date), mode='lines+markers',
                line=dict(color=COLORS['dam'], width=3),
                marker=dict(size=8, line=dict(width=2, color=COLORS['ring'])) if polished else {},
                visible=visible, legendgroup=var
            ))
            if context:
                fig.add_trace(_ramp_bar_trace(day_z, var, visible, var))

    label0, unit0 = var_map[var_keys[default_var_idx]]
    xaxis = hour_xaxis()
    if polished:
        xaxis.update(showspikes=True, spikemode='across', spikesnap='cursor',
                      spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'], gridcolor=COLORS['grid'])

    title = None if polished else f'{tab_label} - Hourly Profile - {label0} ({DAY_OPTION_STRS[default_day_idx]})'
    yaxis = dict(gridcolor=COLORS['grid'], hoverformat='.1f') if polished else dict(hoverformat='.1f')

    fig.update_layout(
        template='plotly_dark',
        title=title,
        legend=dict(orientation='v', yanchor='middle', y=0.5, xanchor='left', x=1.02),
        xaxis_title='Hour', yaxis_title=f'{label0} ({unit0})',
        xaxis=xaxis,
        yaxis=yaxis,
        hovermode='x unified' if polished else 'closest',
        margin=dict(t=30, b=60, r=140) if polished else dict(t=60, b=60, r=140),
        height=PROFILE_HEIGHT if polished else 500
    )
    if context:
        _ramp_panel_layout(fig, unit0)
    return fig


ENSEMBLE_TRACES = 2  # the p10/p90 pair build_weather_grid_figs prepends to each day's group

# Fuel colors for the supply-mix chart. Not from COLORS: those encode series *roles*
# (DAM/RTM/predicted/positive/negative) and reusing them here would make e.g. gas share a
# color with "RTM" for no reason. These are picked for the fuels themselves -- nuclear and
# hydro cool and steady, gas warm, wind and solar in their conventional greens/yellows.
FUEL_COLORS = {
    'Nuclear': '#7f8fa6',
    'Hydro': '#2980b9',
    'Gas': '#e67e22',
    'Wind': '#27ae60',
    'Solar': '#f1c40f',
    'Biofuel': '#8e6e53',
}


def _adequacy_mini_layout(y_title):
    return dict(
        template='plotly_dark', title=None, showlegend=False,
        xaxis=hour_xaxis(dtick=4, showspikes=True, spikemode='across', spikesnap='cursor',
                          spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'],
                          gridcolor=COLORS['grid']),
        yaxis=dict(title=y_title, gridcolor=COLORS['grid'], hoverformat=',.0f'),
        hovermode='x unified', margin=dict(t=10, b=30, l=60, r=10), height=240,
    )


def build_adequacy_grid_figs(df, var_map, default_day_idx=None):
    """Three compact hourly charts that sit under the supply-mix stack: how tight the system
    is, how much plant is out, and how much renewable output is expected.

    Unlike the mix chart these work for future days: capacity_excess_shortfall, the *_outages
    columns and the *_forecasted columns are all published ahead, while *_scheduled only fills
    in once the day-ahead market has run. Returns {key: (title, fig)}; keys double as div-id
    suffixes.

    Renewable output is plotted in MW rather than as a share of supply. A share needs scheduled
    output in the denominator and that doesn't exist for future days -- substituting
    total_forecast_supply (available capacity) reads 16.6% against the real 24.6% on a day
    where both can be computed, an 8-point bias, so it would be the same label reporting a
    different quantity."""
    default_day_idx = default_day_idx if default_day_idx is not None else default_date_idx
    df_dates = df['interval_start_local'].dt.date

    outage_cols = [('nuclear_outages', 'Nuclear'), ('gas_outages', 'Gas'), ('hydro_outages', 'Hydro'),
                   ('wind_outages', 'Wind'), ('solar_outages', 'Solar')]
    renew_cols = [('hydro_forecasted_mwh', 'Hydro'), ('wind_forecasted', 'Wind'),
                  ('solar_forecasted', 'Solar')]

    margin_fig, outage_fig, renew_fig = go.Figure(), go.Figure(), go.Figure()
    for di, date in enumerate(DAY_OPTIONS):
        visible = (di == default_day_idx)
        day = df[df_dates == date].sort_values('hour')
        hours = day['hour'].tolist()

        margin = day['capacity_excess_shortfall'].tolist() if 'capacity_excess_shortfall' in day.columns else []
        margin_fig.add_trace(go.Scatter(
            x=hours, y=margin, mode='lines+markers', name='Capacity margin',
            line=dict(color=COLORS['forecast'], width=2.5),
            marker=dict(size=6, line=dict(width=1.5, color=COLORS['ring'])),
            hovertemplate='Margin: %{y:,.0f} MW<extra></extra>', visible=visible,
        ))
        for target, cols, group in ((outage_fig, outage_cols, 'out'), (renew_fig, renew_cols, 'ren')):
            total = None
            for col, label in cols:
                series = day[col] if col in day.columns else None
                if series is not None:
                    total = series.fillna(0) if total is None else total + series.fillna(0)
                target.add_trace(go.Scatter(
                    x=hours, y=series.tolist() if series is not None else [], name=label,
                    mode='lines', stackgroup=group,
                    line=dict(width=0.5, color=FUEL_COLORS.get(label, COLORS['muted'])),
                    fillcolor=FUEL_COLORS.get(label, COLORS['muted']),
                    hovertemplate=f'{label}: %{{y:,.0f}} MW<extra></extra>', visible=visible,
                ))
            # See build_supply_mix_fig: invisible, unstacked, purely to add a Total row to the
            # unified hover box.
            target.add_trace(go.Scatter(
                x=hours, y=total.tolist() if total is not None else [], name='Total',
                mode='lines', line=dict(width=0), opacity=0,
                hovertemplate='<b>Total: %{y:,.0f} MW</b><extra></extra>',
                showlegend=False, visible=visible,
            ))

    margin_fig.update_layout(**_adequacy_mini_layout('MW'))
    outage_fig.update_layout(**_adequacy_mini_layout('MW'))
    renew_fig.update_layout(**_adequacy_mini_layout('MW'))
    scheduled_fig = build_supply_mix_fig(df, var_map, default_day_idx=default_day_idx,
                                          mode='scheduled')
    scheduled_fig.update_layout(**_adequacy_mini_layout('MW'))

    # +1 on the stacked ones for the invisible Total trace appended per day.
    return {
        'margin': ('Capacity margin (supply &minus; requirement)', margin_fig, 1),
        'outage': ('Capacity on outage, by fuel', outage_fig, len(outage_cols) + 1),
        'scheduled': ('Scheduled generation (past days only)', scheduled_fig, len(var_map) + 1),
    }


def build_supply_mix_fig(df, var_map, default_day_idx=None, mode='scheduled'):
    """The day's supply by fuel, stacked -- the shape of it, not just the total. One trace
    group per day in the Day picker, same visibility machinery as every other chart here.

    Stacked area rather than lines: the fuels sum to a real quantity, so the stack's outline
    means something and each band's thickness is that fuel's contribution. Lines would show
    six unrelated curves and lose both.

    mode='scheduled' plots the *_scheduled columns: what the day-ahead market actually
    scheduled. Only exists once that market has run, so it is blank for future days.

    mode='available' plots capacity minus outages, which the report publishes for every fuel
    up to ~34 days ahead, so it covers tomorrow. Worth knowing how IESO books wind and solar
    here: their *_capacity is a constant nameplate and the gap to expected output is filed
    under *_outages, so capacity - outages reproduces wind_forecasted / solar_forecasted to
    within 1 MW. The dispatchable fuels behave the way you'd expect instead -- hydro's
    available capacity sits ~2,100 MW above what it's forecast to generate, because it is
    energy-limited rather than unavailable. So this stack is what *could* run, and for
    wind/solar that happens to also be what's expected to run.

    A third option, the report's *_offered columns, is not usable: they are null for every
    fuel on future days."""
    default_day_idx = default_day_idx if default_day_idx is not None else default_date_idx
    df_dates = df['interval_start_local'].dt.date
    fig = go.Figure()
    for di, date in enumerate(DAY_OPTIONS):
        visible = (di == default_day_idx)
        day = df[df_dates == date].sort_values('hour')
        hours = day['hour'].tolist()
        total = None
        for col, label in var_map.items():
            if mode == 'available':
                fuel = col.rsplit('_', 1)[0]
                cap, out = f'{fuel}_capacity', f'{fuel}_outages'
                series = (day[cap] - day[out]) if cap in day.columns and out in day.columns else None
            else:
                series = day[col] if col in day.columns else None
            values = series.tolist() if series is not None else []
            if series is not None:
                total = series.fillna(0) if total is None else total + series.fillna(0)
            fig.add_trace(go.Scatter(
                x=hours, y=values,
                name=label, mode='lines', stackgroup='mix',
                line=dict(width=0.5, color=FUEL_COLORS.get(label, COLORS['muted'])),
                fillcolor=FUEL_COLORS.get(label, COLORS['muted']),
                hovertemplate=f'{label}: %{{y:,.0f}} MW<extra></extra>',
                visible=visible,
            ))
        # A zero-width trace carrying the stack total, so the unified hover box ends with a
        # "Total" line. stackgroup is deliberately omitted -- joining the stack would add the
        # total on top of itself and double the plotted height.
        fig.add_trace(go.Scatter(
            x=hours, y=total.tolist() if total is not None else [],
            name='Total', mode='lines', line=dict(width=0), opacity=0,
            hovertemplate='<b>Total: %{y:,.0f} MW</b><extra></extra>',
            showlegend=False, visible=visible,
        ))
    fig.update_layout(
        template='plotly_dark', title=None,
        legend=dict(orientation='v', yanchor='middle', y=0.5, xanchor='left', x=1.02),
        xaxis_title='Hour', yaxis_title='Scheduled generation (MW)',
        xaxis=hour_xaxis(showspikes=True, spikemode='across', spikesnap='cursor',
                          spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'],
                          gridcolor=COLORS['grid']),
        yaxis=dict(gridcolor=COLORS['grid'], hoverformat=',.0f'),
        hovermode='x unified',
        margin=dict(t=30, b=60, r=140), height=PROFILE_HEIGHT,
    )
    return fig


def build_weather_grid_figs(df, time_col, var_map, default_day_idx=None, confidence=None):
    """Small multiples: one compact chart per variable instead of one big chart with a
    variable dropdown, so every variable (temperature, wind, precipitation...) is visible
    at a glance. Same 7d-avg / previous-day / selected-day trace layout as
    build_wide_hourly_fig, just split one-figure-per-variable; the shared 3-color meaning
    is explained once via an external legend instead of repeating a legend on every tile.
    Each figure is registered with a single-item 'zones' list (itself) purely so it can
    reuse the existing registerFig/applyFigSelection date-sync machinery -- there's no
    per-tile selector, only the shared Day picker.

    confidence (see update_weather_confidence.py) adds an ensemble p10-p90 band behind the
    selected-day line: how far apart ECMWF's 51 members are for that hour, i.e. how much the
    forecast itself is worth trusting. It's drawn first so it sits behind the lines, and it's
    best-effort -- the ensemble endpoint only serves a few days around now, so most days in
    the picker get an empty (but still present, to keep the trace count fixed) band."""
    default_day_idx = default_day_idx if default_day_idx is not None else default_date_idx
    df_dates = df[time_col].dt.date
    conf_dates = confidence['timestamp'].dt.date if confidence is not None else None
    figs = {}
    for var in var_map:
        fig = go.Figure()
        for di, date in enumerate(DAY_OPTIONS):
            visible = (di == default_day_idx)
            day_z, prev_z, avg_z, prev_date = _reference_series(df, df_dates, var, date)

            lo_x, lo_y, hi_y = [], [], []
            if confidence is not None and f'{var}_p10' in confidence.columns:
                band = confidence[conf_dates == date].sort_values('hour')
                band = band[band[f'{var}_p10'].notna() & band[f'{var}_p90'].notna()]
                if not band.empty:
                    lo_x = band['hour'].tolist()
                    lo_y = band[f'{var}_p10'].tolist()
                    hi_y = band[f'{var}_p90'].tolist()
            fig.add_trace(go.Scatter(
                x=lo_x, y=lo_y, mode='lines', line=dict(width=0),
                hoverinfo='skip', showlegend=False, visible=visible
            ))
            fig.add_trace(go.Scatter(
                x=lo_x, y=hi_y, mode='lines', line=dict(width=0), fill='tonexty',
                fillcolor='rgba(52,152,219,0.16)', name='Ensemble p10-p90',
                hoverinfo='skip', showlegend=False, visible=visible
            ))

            fig.add_trace(go.Scatter(
                x=avg_z['hour'], y=avg_z[var], name='7d Average', mode='lines',
                line=dict(color=COLORS['avg'], dash='dot', width=1.5), visible=visible
            ))
            fig.add_trace(go.Scatter(
                x=prev_z['hour'], y=prev_z[var], name=str(prev_date), mode='lines+markers',
                line=dict(color=COLORS['prev_day'], dash='dash'), marker=dict(size=5, line=dict(width=1, color=COLORS['ring'])),
                visible=visible
            ))
            fig.add_trace(go.Scatter(
                x=day_z['hour'], y=day_z[var], name=str(date), mode='lines+markers',
                line=dict(color=COLORS['dam'], width=2.5), marker=dict(size=6, line=dict(width=1.5, color=COLORS['ring'])),
                visible=visible
            ))

        fig.update_layout(
            template='plotly_dark',
            title=None,
            showlegend=False,
            xaxis=hour_xaxis(dtick=4, showspikes=True, spikemode='across', spikesnap='cursor',
                              spikedash='dot', spikethickness=1, spikecolor=COLORS['muted'], gridcolor=COLORS['grid']),
            yaxis=dict(gridcolor=COLORS['grid'], hoverformat='.1f'),
            hovermode='x unified',
            margin=dict(t=10, b=30, l=45, r=10),
            height=240
        )
        figs[var] = fig
    return figs


def build_wide_table_fig(df, time_col, var_map, default_var_idx, tab_label, colorscale='Thermal', polished=False,
                         number_format='.1f'):
    """Same rolling-window heatmap as build_table_fig. polished=False keeps the native Plotly
    updatemenu dropdown to pick the variable; polished=True drops it since variable switching
    is then driven externally (the shared day-bar selector, relabeled 'Variable' for this tab)."""
    var_keys = list(var_map.keys())
    df_table = df[(df[time_col].dt.date >= table_start_date) & (df[time_col].dt.date <= today_date)].copy()
    df_table['date'] = df_table[time_col].dt.date.astype(str)

    fig = go.Figure()
    for i, var in enumerate(var_keys):
        label, unit = var_map[var]
        pivot = (df_table.pivot_table(index='date', columns='hour', values=var, aggfunc='mean')
                 .reindex(index=SELECTABLE_DATE_STRS, columns=range(1, 25)))
        zmin, zmax = pivot.min().min(), pivot.max().max()
        if pd.isna(zmin) or pd.isna(zmax) or zmin == zmax:
            zmin, zmax = 0, 1

        fig.add_trace(go.Heatmap(
            # Plain Python lists, not the numpy/pandas objects themselves: plotly.py encodes
            # numpy-backed numeric arrays as compact base64 ({"dtype":...,"bdata":...}) which
            # copyTableTSV (see generar_web.py) can't read directly off the rendered figure --
            # plain lists always serialize as ordinary JSON arrays.
            # Cell labels come from z itself: a separate text array repeated every value as a
            # string (and printed 'nan' in empty cells).
            z=pivot.values.tolist(), x=list(pivot.columns), y=list(pivot.index),
            texttemplate=f'%{{z:{number_format}}}', textfont=dict(size=11),
            colorscale=colorscale, zmin=zmin, zmax=zmax,
            colorbar=dict(title=unit),
            visible=(i == default_var_idx),
            hovertemplate=f'Date %{{y}}, Hour %{{x}}<br>{label}: %{{z:{number_format}}} {unit}<extra></extra>'
        ))

    label0 = var_map[var_keys[default_var_idx]][0]
    title = None if polished else f'{tab_label} - Hourly Table - {label0} (last {TABLE_DAYS} days)'
    layout_kwargs = dict(
        template='plotly_dark',
        title=title,
        xaxis_title='Hour', yaxis_title='Date',
        xaxis=dict(dtick=1, side='top'),
        yaxis=dict(tickmode='array', tickvals=SELECTABLE_DATE_STRS, ticktext=SELECTABLE_DATE_STRS),
        margin=dict(t=50, b=40, r=40) if polished else dict(t=90, b=40, r=40),
        height=(100 if polished else 130) + TABLE_DAYS * TABLE_ROW_HEIGHT
    )
    if not polished:
        buttons = [
            dict(label=var_map[var][0], method='update',
                 args=[{'visible': [j == i for j in range(len(var_keys))]},
                       {'title': f'{tab_label} - Hourly Table - {var_map[var][0]} (last {TABLE_DAYS} days)'}])
            for i, var in enumerate(var_keys)
        ]
        layout_kwargs['updatemenus'] = [dict(buttons=buttons, direction='down', x=1.0, y=1.12, xanchor='right', yanchor='top',
                                              active=default_var_idx, showactive=True)]
    fig.update_layout(**layout_kwargs)
    return fig
