"""Shared presentation constants: chart colors and figure sizes.

Deliberately free of any data loading or pandas import, so a page that only needs the look
(generar_portfolio.py, which reads its own small CSV) can pull the palette without importing
dashboard_data.py -- that module reads ~20MB of price/weather CSVs at import time, which is
pure waste for a caller that just wants a hex value."""

# One source of truth for the hex values that carry meaning -- series identity, direction,
# tab-group accents -- across dashboard_figures.py, generar_web.py and generar_portfolio.py
# (and, loosely, generar_simulator.py, which mirrors these by eye since it's a deliberately
# separate page). Structural UI chrome (panel backgrounds, borders, body text) stays local to
# each file's own CSS since it isn't data-carrying and doesn't need to change in lockstep
# with a chart color.
COLORS = {
    'dam': '#3498db',              # DAM / "today" line, market-group tab accent
    'rtm': '#e67e22',              # RTM line
    'predicted': '#9b59b6',        # ML forecast "Predicted" line, predict-group tab accent
    'forecast': '#14b8a6',         # weather/load/wind group tab accent
    'positive': '#2ecc71',         # positive spread / correct call / confident-hour marker
    'negative': '#e74c3c',         # negative spread / incorrect call
    'avg': '#6b7280',              # 7d-average reference line (polished)
    'avg_legacy': '#888',          # 7d-average / other muted secondary reference line
    'prev_day': '#e8a33d',         # previous-day reference line (polished)
    'prev_day_legacy': '#f1c40f',  # previous-day reference line (non-polished)
    'muted': '#666',               # spike/crosshair lines, hlines, secondary reference lines
    'grid': '#242424',             # gridlines
    'ring': '#111',                # marker ring / chart surface color
}

# Spread Signal: the call's sign picks the hue (green DART > 0, red DART < 0), the tier picks
# the shade (high = the full COLORS value, medium = a darker cut of the same hue), no call = grey.
# Read by dashboard_figures.build_signal_bars and by the page CSS/JS in generar_web.py.
TIER_COLORS = {
    ('DART > 0', 'high'): COLORS['positive'], ('DART > 0', 'medium'): '#1e9e55',
    ('DART < 0', 'high'): COLORS['negative'], ('DART < 0', 'medium'): '#b03a2e',
    'none': '#5a5a5a',
}

TABLE_BUCKET_SIZE = 100  # $/MWh step size for the discrete table color scales
# DAM and RTM hourly tables, one scale per market: fixed $/MWh band edges, so a colour always
# means the same price on that tab. The outer edges only bound the first and last band
# (anything beyond takes the end colour); negative prices get PRICE_TABLE_NEGATIVE.
#   colors     -- what the bands from $0 up step through (a Plotly scale name or [[0, c], [1, c]])
#   white_text -- True when every band is dark enough for white cell text; False lets Plotly
#                 pick dark or light text per cell
PRICE_TABLES = {
    # White (cheap) to dark blue (expensive), $40 steps.
    'DAM': dict(edges=[-40, 0, 40, 80, 120, 160, 200], colors='Blues', white_text=False),
    # White (cheap) to dark red (expensive), $50 steps: longer tails than DAM (spikes past $300).
    'RTM': dict(edges=[-50, 0, 50, 100, 150, 200, 250], colors='Reds', white_text=False),
}
PRICE_TABLE_NEGATIVE = '#2b7a78'  # muted teal

# Spread (DAM - RTM) hourly table: $50 bands either side of zero, green for DAM above RT and
# red for below, light near zero and darker the bigger the spread. The outer edges only bound
# the last band each side (anything beyond takes the end colour). palette_range is the part
# of each Plotly palette used, so the bands near zero stay soft.
SPREAD_TABLE = dict(edges=[-250, -200, -150, -100, -50, 0, 50, 100, 150, 200, 250],
                    negative='Reds', positive='Greens', palette_range=(0.25, 0.9))

# DAM and RTM hourly profile charts, in the same colour family as their table: the day's line
# (and its max/min labels), the day before (dashed, a lighter shade) and the 7-day band.
PRICE_VIEW_COLORS = {
    'DAM': dict(day='#3498db', prev='#9ecae1', band='rgba(52,152,219,0.15)'),
    'RTM': dict(day='#e74c3c', prev='#f4a582', band='rgba(231,76,60,0.15)'),
}
TABLE_ROW_HEIGHT = 26    # px per date row in the hourly heatmap tables -- height scales with the row count instead of being fixed
PROFILE_HEIGHT = 380     # px for every single-panel line chart (hourly profile + forecast tabs) -- one shared value so they read as one page
SPREAD_HEIGHT = 570      # px for the Spread tab's 2-panel chart -- taller than a single panel needs


# Page font: Inter (Google Fonts), falling back to the system UI font if it can't load.
# FONT_HEAD goes in every page's <head>, after its own <style>. Tabular figures ('tnum') make
# every digit the same width, so numbers line up -- only in tables and charts, since Inter also
# widens hyphens with it ('2026 - 12 - 04' in the date box). Plotly writes its own font onto
# each chart text, hence the !important rule that brings the charts in line too.
FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif"
FONT_HEAD = f"""<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
  body, button, select, input {{ font-family:{FONT_STACK}; }}
  table {{ font-feature-settings:'tnum' 1; }}
  .js-plotly-plot .plotly text {{ font-family:{FONT_STACK} !important; font-feature-settings:'tnum' 1; }}
</style>"""
