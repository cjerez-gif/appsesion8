import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import scipy.stats as si
from scipy.interpolate import griddata
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import plotly.graph_objects as go

# -------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# -------------------------------------------------------------
st.set_page_config(
    page_title="Superficie de Volatilidad Implícita 3D",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Superficie de Volatilidad Implícita 3D con Datos Reales")
st.markdown(
    "Descarga de cadenas de opciones reales, cálculo numérico de **Volatilidad Implícita** "
    "(Black-Scholes + Newton-Raphson/Bisección) e interpolación 3D mediante **Procesos Gaussianos**."
)

# -------------------------------------------------------------
# FUNCIONES MATEMÁTICAS Y FINANCIERAS
# -------------------------------------------------------------
def bs_call_price(S0, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return max(0.0, S0 - K)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * si.norm.cdf(d1, 0.0, 1.0) - K * np.exp(-r * T) * si.norm.cdf(d2, 0.0, 1.0)

def bs_call_price_and_delta(S0, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        price = max(0.0, S0 - K)
        delta = 1.0 if S0 > K else 0.0
        return price, delta
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    price = S0 * si.norm.cdf(d1, 0.0, 1.0) - K * np.exp(-r * T) * si.norm.cdf(d2, 0.0, 1.0)
    delta = si.norm.cdf(d1, 0.0, 1.0)
    return price, delta

def bs_vega(S0, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S0 * np.sqrt(T) * si.norm.pdf(d1, 0.0, 1.0)

def find_implied_volatility(S0, K, T, r, market_price, max_iterations=100, tolerance=1e-5):
    sigma_guess = 0.30
    for _ in range(max_iterations):
        theoretical_price = bs_call_price(S0, K, T, r, sigma_guess)
        diff = theoretical_price - market_price
        if abs(diff) < tolerance:
            return sigma_guess
        vega = bs_vega(S0, K, T, r, sigma_guess)
        if abs(vega) < 1e-4:
            break
        sigma_guess = sigma_guess - diff / vega
        sigma_guess = np.clip(sigma_guess, 0.001, 3.0)
    return sigma_guess

def find_implied_volatility_robust(S0, K, T, r, market_price):
    intrinsic_value = max(0.0, S0 - K * np.exp(-r * T))
    if market_price <= intrinsic_value:
        return np.nan

    implied_vol = find_implied_volatility(S0, K, T, r, market_price)

    if implied_vol is None or implied_vol <= 0.011 or implied_vol >= 2.99:
        low_vol, high_vol = 1e-5, 4.0
        for _ in range(80):
            mid_vol = (low_vol + high_vol) / 2
            price_mid = bs_call_price(S0, K, T, r, mid_vol)
            if abs(price_mid - market_price) < 1e-4:
                return mid_vol
            if price_mid < market_price:
                low_vol = mid_vol
            else:
                high_vol = mid_vol
        return mid_vol

    return implied_vol

# -------------------------------------------------------------
# DESCARGA Y PROCESAMIENTO DE DATOS (CON CACHÉ)
# -------------------------------------------------------------
@st.cache_data(ttl=600, show_spinner=False)
def load_options_data(ticker_symbol):
    ticker_obj = yf.Ticker(ticker_symbol)
    hist = ticker_obj.history(period='1d')
    if hist.empty:
        return None, None

    S0 = float(hist['Close'].iloc[-1])
    expirations = ticker_obj.options
    if not expirations:
        return S0, pd.DataFrame()

    all_options = []
    fecha_hoy = datetime.now()

    for exp in expirations:
        opt_chain = ticker_obj.option_chain(exp)
        calls = opt_chain.calls.copy()
        calls['Type'] = 'Call'
        puts = opt_chain.puts.copy()
        puts['Type'] = 'Put'
        merged = pd.concat([calls, puts], ignore_index=True)

        fecha_vence = datetime.strptime(exp, '%Y-%m-%d')
        dias_al_vencimiento = (fecha_vence - fecha_hoy).days
        T = dias_al_vencimiento / 365.25

        merged['T'] = T
        merged['Expiration'] = exp
        all_options.append(merged)

    df_options = pd.concat(all_options, ignore_index=True)
    return S0, df_options

@st.cache_data(show_spinner=False)
def compute_surface(df_filtered, S0, r_rate):
    df = df_filtered.copy()
    df['Implied_Vol'] = df.apply(
        lambda row: find_implied_volatility_robust(
            S0=S0, K=row['strike'], T=row['T'], r=r_rate, market_price=row['Market_Price']
        ),
        axis=1
    )

    df_clean = df.dropna(subset=['Implied_Vol']).copy()
    df_clean = df_clean[(df_clean['Implied_Vol'] > 0.01) & (df_clean['Implied_Vol'] < 1.8)].copy()

    if len(df_clean) < 10:
        return df_clean, None, None, None

    X_real = df_clean['strike'].values / S0
    Y_real = df_clean['T'].values
    Z_real = df_clean['Implied_Vol'].values

    max_points = 500
    if len(X_real) > max_points:
        np.random.seed(42)
        indices = np.random.choice(len(X_real), max_points, replace=False)
        X_fit, Y_fit, Z_fit = X_real[indices], Y_real[indices], Z_real[indices]
    else:
        X_fit, Y_fit, Z_fit = X_real, Y_real, Z_real

    points_fit = np.column_stack((X_fit, Y_fit))
    kernel = C(1.0, (1e-3, 1e3)) * RBF([0.25, 0.5], (1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.005, n_restarts_optimizer=2, random_state=42)
    gp.fit(points_fit, Z_fit)

    grid_x, grid_y = np.mgrid[
        X_real.min():X_real.max():100j,
        Y_real.min():Y_real.max():100j
    ]
    grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    grid_z = gp.predict(grid_points).reshape(grid_x.shape)

    return df_clean, grid_x, grid_y, grid_z

# -------------------------------------------------------------
# BARRA LATERAL (PARÁMETROS DE USUARIO)
# -------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Parámetros del Modelo")
    ticker = st.text_input("Ticker del Activo", value="MU").upper().strip()
    r_rate = st.number_input("Tasa Libre de Riesgo (r)", min_value=0.0, max_value=0.20, value=0.045, step=0.005, format="%.3f")
    
    st.subheader("Filtros de Liquidez")
    min_days = st.slider("Días mínimos al vencimiento", min_value=1, max_value=60, value=15)
    moneyness_range = st.slider(
        "Rango de Moneyness (K / S0)",
        min_value=0.50,
        max_value=1.50,
        value=(0.85, 1.15),
        step=0.05
    )
    min_price = st.number_input("Precio mínimo de opción ($)", min_value=0.01, max_value=5.0, value=0.10, step=0.05)
    option_type = st.selectbox("Tipo de Contrato", options=["Call", "Put"], index=0)

    if st.button("🔄 Actualizar Datos de Mercado"):
        st.cache_data.clear()

# -------------------------------------------------------------
# EJECUCIÓN PRINCIPAL
# -------------------------------------------------------------
with st.spinner(f"Descargando cadena de opciones para {ticker}..."):
    S0, df_options = load_options_data(ticker)

if S0 is None:
    st.error(f"❌ No se encontró información para el ticker **{ticker}**. Verifica el símbolo.")
    st.stop()

if df_options.empty:
    st.warning(f"⚠️ El activo **{ticker}** no tiene contratos de opciones disponibles en Yahoo Finance.")
    st.stop()

# Aplicar filtros seleccionados
df_options['Market_Price'] = np.where(
    (df_options['bid'] > 0) & (df_options['ask'] > 0),
    (df_options['bid'] + df_options['ask']) / 2,
    df_options['lastPrice']
)

df_filtered = df_options[
    (df_options['T'] > min_days / 365.25) &
    (df_options['Market_Price'] > min_price) &
    (df_options['strike'] > moneyness_range[0] * S0) &
    (df_options['strike'] < moneyness_range[1] * S0) &
    (df_options['Type'] == option_type)
].copy()

with st.spinner("Calculando volatilidades implícitas y ajustando superficie 3D..."):
    df_clean_vols, grid_x, grid_y, grid_z = compute_surface(df_filtered, S0, r_rate)

# Métricas superiores
col1, col2, col3, col4 = st.columns(4)
col1.metric("Precio Spot (S0)", f"${S0:.2f}")
col2.metric("Contratos Descargados", f"{len(df_options):,}")
col3.metric("Contratos Válidos", f"{len(df_clean_vols):,}")
if not df_clean_vols.empty:
    col4.metric("IV Promedio", f"{df_clean_vols['Implied_Vol'].mean()*100:.2f}%")
else:
    col4.metric("IV Promedio", "N/A")

if grid_z is None:
    st.error("No hay suficientes contratos válidos tras el filtrado para construir la superficie 3D. Amplía el rango de Moneyness o reduce los filtros.")
    st.stop()

# -------------------------------------------------------------
# GRÁFICO 3D INTERACTIVO
# -------------------------------------------------------------
st.subheader(f"Superficie de Volatilidad Dinámica - {ticker}")

fig = go.Figure(
    data=[
        go.Surface(
            x=grid_x,
            y=grid_y,
            z=grid_z,
            colorscale='Viridis',
            colorbar_title='Vol. Implícita (σ)',
            opacity=0.96,
            lighting=dict(ambient=0.55, diffuse=0.85, specular=0.2, roughness=0.4)
        )
    ]
)

fig.update_layout(
    scene=dict(
        xaxis=dict(title='Moneyness (K / S0)', gridcolor='rgb(240, 240, 240)', backgroundcolor='rgb(255, 255, 255)', showbackground=True),
        yaxis=dict(title='Tiempo al Vencimiento (T en años)', gridcolor='rgb(240, 240, 240)', backgroundcolor='rgb(255, 255, 255)', showbackground=True),
        zaxis=dict(title='Volatilidad Implícita (σ)', gridcolor='rgb(240, 240, 240)', backgroundcolor='rgb(255, 255, 255)', showbackground=True),
        aspectratio=dict(x=1.0, y=1.0, z=0.8),
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))
    ),
    autosize=True,
    height=700,
    margin=dict(l=20, r=20, b=20, t=40)
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------------
# CONSULTA DISCRETA Y VALORACIÓN BLACK-SCHOLES
# -------------------------------------------------------------
st.divider()
st.subheader("🔍 Simulador e Interpolación Puntual de Contrato")

c1, c2 = st.columns(2)
with c1:
    k_input = st.number_input("Strike deseado (K)", min_value=1.0, value=float(round(S0, 0)), step=1.0)
with c2:
    dias_input = st.number_input("Días al vencimiento", min_value=1, max_value=1000, value=32, step=1)

moneyness_query = k_input / S0
t_query = dias_input / 365.25

# Interpolación sobre la superficie calculada
x_flat, y_flat, z_flat = np.ravel(grid_x), np.ravel(grid_y), np.ravel(grid_z)
mask = ~np.isnan(z_flat)
val = griddata((x_flat[mask], y_flat[mask]), z_flat[mask], (moneyness_query, t_query), method='linear')
if np.isnan(val):
    val = griddata((x_flat[mask], y_flat[mask]), z_flat[mask], (moneyness_query, t_query), method='nearest')

iv_interpolada = float(val)
precio_teorico, delta_teorico = bs_call_price_and_delta(S0, k_input, t_query, r_rate, iv_interpolada)

res1, res2, res3, res4 = st.columns(4)
res1.metric("Moneyness (K / S0)", f"{moneyness_query:.4f}")
res2.metric("Tiempo (T años)", f"{t_query:.4f}")
res3.metric("IV Interpolada (σ)", f"{iv_interpolada * 100:.2f}%")
res4.metric("Precio Call / Delta", f"${precio_teorico:.2f} | Δ {delta_teorico:.3f}")

# -------------------------------------------------------------
# TABLA DE DATOS Y TEORÍA
# -------------------------------------------------------------
with st.expander("📋 Ver Tabla de Contratos Filtrados"):
    st.dataframe(
        df_clean_vols[['Expiration', 'T', 'strike', 'Market_Price', 'volume', 'Implied_Vol']]
        .sort_values(by=['Expiration', 'strike']),
        use_container_width=True
    )

with st.expander("📚 Notas Teóricas: Smile, Skew y Estructura Temporal"):
    st.markdown("""
    * **Volatility Smile / Skew (Sesgo de Volatilidad)**: En cortes transversales a un mismo vencimiento $T$, la volatilidad implícita no es plana. Presenta una forma de sonrisa (*Smile*) o sesgo (*Skew*) asimétrico, reflejando la aversión al riesgo del mercado ante movimientos bruscos (riesgo de cola).
    * **Term Structure (Estructura Temporal)**: A lo largo del eje del tiempo al vencimiento $T$, los vencimientos cercanos suelen reaccionar con mayor brusquedad a eventos corporativos o macroeconómicos, mientras que los vencimientos lejanos tienden a suavizarse.
    """)
