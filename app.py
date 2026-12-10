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
    page_title="Mesa de Volatilidad, Griegas y Arbitraje",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Superficie de Volatilidad 3D, Griegas y Mesa de Arbitraje")
st.markdown(
    "Motor cuantitativo basado en **Black-Scholes-Merton**, solver híbrido **Newton-Raphson + Bisección**, "
    "interpolación 3D mediante **Procesos Gaussianos** y calculadora manual de valoración y griegas."
)

# -------------------------------------------------------------
# 1. NÚCLEO MATEMÁTICO BLACK-SCHOLES Y GRIEGAS (CALL Y PUT)
# -------------------------------------------------------------
def bs_price(S0, K, T, r, sigma, option_type="Call"):
    """Precio teórico europeo (Call o Put) bajo Black-Scholes-Merton."""
    if T <= 0 or sigma <= 0:
        if option_type == "Call":
            return max(0.0, S0 - K)
        return max(0.0, K - S0)

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "Call":
        return S0 * si.norm.cdf(d1, 0.0, 1.0) - K * np.exp(-r * T) * si.norm.cdf(d2, 0.0, 1.0)
    else:
        return K * np.exp(-r * T) * si.norm.cdf(-d2, 0.0, 1.0) - S0 * si.norm.cdf(-d1, 0.0, 1.0)


def bs_greeks(S0, K, T, r, sigma, option_type="Call"):
    """
    Calcula precio teórico y todas las griegas de primer y segundo orden:
    Delta, Gamma, Vega (por 1% y por 1.00), Theta (anual y diario) y Rho (por 1% y por 1.00).
    """
    if T <= 0 or sigma <= 0:
        price = bs_price(S0, K, T, r, sigma, option_type)
        delta = (1.0 if S0 > K else 0.0) if option_type == "Call" else (-1.0 if S0 < K else 0.0)
        return {
            "price": price, "delta": delta, "gamma": 0.0,
            "vega_raw": 0.0, "vega_1pct": 0.0,
            "theta_annual": 0.0, "theta_daily": 0.0,
            "rho_raw": 0.0, "rho_1pct": 0.0
        }

    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    nd1 = si.norm.pdf(d1, 0.0, 1.0)
    Nd1 = si.norm.cdf(d1, 0.0, 1.0)
    Nd2 = si.norm.cdf(d2, 0.0, 1.0)
    N_neg_d1 = si.norm.cdf(-d1, 0.0, 1.0)
    N_neg_d2 = si.norm.cdf(-d2, 0.0, 1.0)

    gamma = nd1 / (S0 * sigma * sqrt_T)
    vega_raw = S0 * sqrt_T * nd1  # Sensibilidad ante cambio de 1.00 (100%) en sigma

    if option_type == "Call":
        price = S0 * Nd1 - K * np.exp(-r * T) * Nd2
        delta = Nd1
        theta_annual = -(S0 * nd1 * sigma) / (2.0 * sqrt_T) - r * K * np.exp(-r * T) * Nd2
        rho_raw = K * T * np.exp(-r * T) * Nd2
    else:
        price = K * np.exp(-r * T) * N_neg_d2 - S0 * N_neg_d1
        delta = Nd1 - 1.0
        theta_annual = -(S0 * nd1 * sigma) / (2.0 * sqrt_T) + r * K * np.exp(-r * T) * N_neg_d2
        rho_raw = -K * T * np.exp(-r * T) * N_neg_d2

    return {
        "price": float(price),
        "delta": float(delta),
        "gamma": float(gamma),
        "vega_raw": float(vega_raw),
        "vega_1pct": float(vega_raw / 100.0),         # Cambio en prima por +1% de IV
        "theta_annual": float(theta_annual),
        "theta_daily": float(theta_annual / 365.25),   # Decaimiento temporal diario
        "rho_raw": float(rho_raw),
        "rho_1pct": float(rho_raw / 100.0)             # Cambio en prima por +1% en tasa r
    }


def bs_vega(S0, K, T, r, sigma):
    """Vega analítico idéntico para Call y Put europeas."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S0 * np.sqrt(T) * si.norm.pdf(d1, 0.0, 1.0)


def find_implied_volatility(S0, K, T, r, market_price, option_type="Call", max_iterations=100, tolerance=1e-5):
    """Solver Newton-Raphson fiel a tu implementación original."""
    sigma_guess = 0.30

    for _ in range(max_iterations):
        theoretical_price = bs_price(S0, K, T, r, sigma_guess, option_type)
        diff = theoretical_price - market_price

        if abs(diff) < tolerance:
            return sigma_guess

        vega = bs_vega(S0, K, T, r, sigma_guess)
        if abs(vega) < 1e-4:
            break

        sigma_guess = sigma_guess - diff / vega

        if sigma_guess <= 0:
            sigma_guess = 0.001
        elif sigma_guess > 3.0:
            sigma_guess = 3.0

    return sigma_guess


def find_implied_volatility_robust(S0, K, T, r, market_price, option_type="Call"):
    """
    Calculador híbrido exacto de tu código:
    1. Valida límite inferior de no-arbitraje (Call y Put).
    2. Intenta Newton-Raphson.
    3. Respaldo garantizado con Bisección si Newton-Raphson no converge o toca extremos.
    """
    if T <= 0 or market_price <= 0:
        return np.nan

    # Límite inferior de no-arbitraje
    if option_type == "Call":
        intrinsic_value = max(0.0, S0 - K * np.exp(-r * T))
    else:
        intrinsic_value = max(0.0, K * np.exp(-r * T) - S0)

    if market_price <= intrinsic_value:
        return np.nan

    implied_vol = find_implied_volatility(S0, K, T, r, market_price, option_type)

    if implied_vol is None or implied_vol <= 0.011 or implied_vol >= 2.99:
        low_vol = 1e-5
        high_vol = 4.0
        mid_vol = 0.30
        for _ in range(80):
            mid_vol = (low_vol + high_vol) / 2.0
            price_mid = bs_price(S0, K, T, r, mid_vol, option_type)
            if abs(price_mid - market_price) < 1e-4:
                return mid_vol
            if price_mid < market_price:
                low_vol = mid_vol
            else:
                high_vol = mid_vol
        return mid_vol

    return implied_vol


def consultar_iv_superficie(grid_x, grid_y, grid_z, k_s0, t_anios):
    """Réplica exacta de tu función anti-NaN i_v(k_s0, t_anios) con griddata + nearest."""
    x_flat = np.ravel(grid_x)
    y_flat = np.ravel(grid_y)
    z_flat = np.ravel(grid_z)

    mask = ~np.isnan(z_flat)
    x_clean, y_clean, z_clean = x_flat[mask], y_flat[mask], z_flat[mask]

    val = griddata((x_clean, y_clean), z_clean, (k_s0, t_anios), method='linear')
    if np.isnan(val):
        val = griddata((x_clean, y_clean), z_clean, (k_s0, t_anios), method='nearest')

    return float(val)


# -------------------------------------------------------------
# 2. DESCARGA Y AJUSTE DE SUPERFICIE (CON CACHÉ)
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
def compute_surface(df_filtered, S0, r_rate, option_type):
    df = df_filtered.copy()
    df['Implied_Vol'] = df.apply(
        lambda row: find_implied_volatility_robust(
            S0=S0,
            K=row['strike'],
            T=row['T'],
            r=r_rate,
            market_price=row['Market_Price'],
            option_type=option_type
        ),
        axis=1
    )

    df_clean = df.dropna(subset=['Implied_Vol']).copy()
    df_clean = df_clean[
        (df_clean['Implied_Vol'] > 0.01) &
        (df_clean['Implied_Vol'] < 1.8)
    ].copy()

    if len(df_clean) < 10:
        return df_clean, None, None, None

    X_real = df_clean['strike'].values / S0
    Y_real = df_clean['T'].values
    Z_real = df_clean['Implied_Vol'].values

    max_points = 500
    if len(X_real) > max_points:
        np.random.seed(42)
        indices = np.random.choice(len(X_real), max_points, replace=False)
        X_real_fit = X_real[indices]
        Y_real_fit = Y_real[indices]
        Z_real_fit = Z_real[indices]
    else:
        X_real_fit = X_real
        Y_real_fit = Y_real
        Z_real_fit = Z_real

    points_real_fit = np.column_stack((X_real_fit, Y_real_fit))

    kernel = C(1.0, (1e-3, 1e3)) * RBF([0.25, 0.5], (1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=0.005, n_restarts_optimizer=2, random_state=42)
    gp.fit(points_real_fit, Z_real_fit)

    grid_x, grid_y = np.mgrid[
        X_real.min():X_real.max():100j,
        Y_real.min():Y_real.max():100j
    ]
    grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    grid_z = gp.predict(grid_points).reshape(grid_x.shape)

    return df_clean, grid_x, grid_y, grid_z


# -------------------------------------------------------------
# BARRA LATERAL GLOBAL
# -------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Parámetros de Mercado")
    ticker = st.text_input("Ticker del Activo", value="MU").upper().strip()
    r_rate = st.number_input("Tasa Libre de Riesgo (r)", min_value=0.0, max_value=0.25, value=0.045, step=0.005, format="%.4f")
    surface_type = st.selectbox("Tipo de Contrato (Superficie)", options=["Call", "Put"], index=0)

    st.subheader("Filtros de Liquidez")
    min_days = st.slider("Días mínimos al vencimiento", min_value=1, max_value=60, value=15)
    moneyness_range = st.slider(
        "Rango de Moneyness (K / S0)",
        min_value=0.50,
        max_value=1.50,
        value=(0.85, 1.15),
        step=0.05
    )
    min_price = st.number_input("Precio mínimo de prima ($)", min_value=0.01, max_value=5.0, value=0.10, step=0.05)

    if st.button("🔄 Actualizar Datos de Mercado"):
        st.cache_data.clear()

# -------------------------------------------------------------
# PESTAÑAS PRINCIPALES
# -------------------------------------------------------------
tab_surface, tab_bs_calc, tab_tools = st.tabs([
    "🌐 Superficie 3D e IV de Mercado",
    "🧮 Calculadora BS, Griegas y Arbitraje (Manual)",
    "🛠️ Traductor Días ↔ Años & Moneyness"
])

# =============================================================
# PESTAÑA 1: SUPERFICIE 3D E INTERPOLACIÓN DE MERCADO
# =============================================================
with tab_surface:
    with st.spinner(f"Descargando cadena de opciones para {ticker}..."):
        S0, df_options = load_options_data(ticker)

    if S0 is None:
        st.error(f"❌ No se encontró información para el ticker **{ticker}**.")
    elif df_options.empty:
        st.warning(f"⚠️ El activo **{ticker}** no tiene contratos de opciones disponibles en Yahoo Finance.")
    else:
        df_options['Market_Price'] = np.where(
            (df_options['bid'] > 0) & (df_options['ask'] > 0),
            (df_options['bid'] + df_options['ask']) / 2.0,
            df_options['lastPrice']
        )

        df_filtered = df_options[
            (df_options['T'] > min_days / 365.25) &
            (df_options['Market_Price'] > min_price) &
            (df_options['strike'] > moneyness_range[0] * S0) &
            (df_options['strike'] < moneyness_range[1] * S0) &
            (df_options['Type'] == surface_type)
        ].copy()

        with st.spinner("Calculando volatilidades implícitas y ajustando Proceso Gaussiano..."):
            df_clean_vols, grid_x, grid_y, grid_z = compute_surface(df_filtered, S0, r_rate, surface_type)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Spot Actual (S0)", f"${S0:.2f}")
        m2.metric("Contratos Totales", f"{len(df_options):,}")
        m3.metric(f"{surface_type}s Válidos", f"{len(df_clean_vols):,}")
        m4.metric("IV Media Superficie", f"{df_clean_vols['Implied_Vol'].mean()*100:.2f}%" if not df_clean_vols.empty else "N/A")

        if grid_z is None:
            st.error("No hay suficientes contratos válidos tras el filtrado para ajustar la superficie 3D.")
        else:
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
                title=f"Superficie de Volatilidad Dinámica ({surface_type}) - {ticker}",
                scene=dict(
                    xaxis=dict(title='Moneyness (K / S0)', gridcolor='rgb(240, 240, 240)', backgroundcolor='rgb(255, 255, 255)', showbackground=True),
                    yaxis=dict(title='Tiempo al Vencimiento (T en años)', gridcolor='rgb(240, 240, 240)', backgroundcolor='rgb(255, 255, 255)', showbackground=True),
                    zaxis=dict(title='Volatilidad Implícita (σ)', gridcolor='rgb(240, 240, 240)', backgroundcolor='rgb(255, 255, 255)', showbackground=True),
                    aspectratio=dict(x=1.0, y=1.0, z=0.8),
                    camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))
                ),
                autosize=True,
                height=680,
                margin=dict(l=20, r=20, b=20, t=50)
            )
            st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("🎯 Consulta Puntual sobre la Superficie (Interpolación Anti-NaN)")

            modo_consulta = st.radio(
                "Modo de entrada:",
                ["Por Strike (K) y Días", "Por Moneyness (K/S0) y T (años)"],
                horizontal=True
            )

            col_q1, col_q2 = st.columns(2)
            if modo_consulta == "Por Strike (K) y Días":
                with col_q1:
                    k_q = st.number_input("Strike (K)", min_value=0.01, value=float(round(S0, 2)), step=1.0)
                with col_q2:
                    dias_q = st.number_input("Días al vencimiento", min_value=1, max_value=2000, value=32, step=1)
                mon_q = k_q / S0
                t_q = dias_q / 365.25
            else:
                with col_q1:
                    mon_q = st.number_input("Moneyness (K / S0)", min_value=0.10, max_value=3.00, value=1.0000, step=0.01, format="%.6f")
                with col_q2:
                    t_q = st.number_input("Tiempo T (en años)", min_value=0.001, max_value=10.0, value=32/365.25, step=0.01, format="%.6f")
                k_q = mon_q * S0
                dias_q = t_q * 365.25

            iv_surf = consultar_iv_superficie(grid_x, grid_y, grid_z, mon_q, t_q)
            greeks_surf = bs_greeks(S0, k_q, t_q, r_rate, iv_surf, surface_type)

            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("Strike / Moneyness", f"${k_q:.2f} ({mon_q:.4f})")
            r2.metric("T (años) / Días", f"{t_q:.4f} ({dias_q:.1f}d)")
            r3.metric("IV Interpolada (σ)", f"{iv_surf * 100:.2f}%")
            r4.metric(f"Prima Teórica {surface_type}", f"${greeks_surf['price']:.2f}")
            r5.metric("Delta (Δ) / Vega (1%)", f"{greeks_surf['delta']:.4f} | ${greeks_surf['vega_1pct']:.3f}")

            with st.expander("📋 Ver Tabla de Contratos Filtrados e IV Calculada"):
                df_show = df_clean_vols[['Expiration', 'T', 'strike', 'bid', 'ask', 'lastPrice', 'Market_Price', 'volume', 'Implied_Vol']].copy()
                df_show['Moneyness'] = df_show['strike'] / S0
                st.dataframe(df_show.sort_values(by=['Expiration', 'strike']), use_container_width=True)

# =============================================================
# PESTAÑA 2: CALCULADORA MANUAL BS, GRIEGAS Y ARBITRAJE
# =============================================================
with tab_bs_calc:
    st.subheader("🧮 Valorador Manual Black-Scholes, Griegas y Detector de Arbitraje")
    st.markdown("Introduce manualmente los parámetros del contrato para valorar **Call y Put simultáneamente**, calcular sus **Griegas** y comparar contra una prima observada en el mercado.")

    c_in1, c_in2, c_in3 = st.columns(3)
    with c_in1:
        s_man = st.number_input("Precio Subyacente (S0)", min_value=0.01, value=833.59, step=1.0, format="%.4f")
        k_man = st.number_input("Precio de Ejercicio / Strike (K)", min_value=0.01, value=830.00, step=1.0, format="%.4f")
    with c_in2:
        unidad_t = st.radio("Ingresar vencimiento en:", ["Días", "Años (T)"], horizontal=True)
        if unidad_t == "Días":
            dias_man = st.number_input("Días al vencimiento", min_value=0.1, max_value=3650.0, value=32.0, step=1.0)
            t_man = dias_man / 365.25
        else:
            t_man = st.number_input("Tiempo al vencimiento T (años)", min_value=0.0001, max_value=10.0, value=0.087611, step=0.01, format="%.6f")
            dias_man = t_man * 365.25
        r_man = st.number_input("Tasa libre de riesgo anual (r)", min_value=0.0, max_value=0.50, value=0.045, step=0.005, format="%.4f")
    with c_in3:
        iv_man_pct = st.number_input("Volatilidad Teórica / Esperada σ (%)", min_value=0.1, max_value=500.0, value=63.69, step=0.5, format="%.2f")
        iv_man = iv_man_pct / 100.0
        st.caption(f"Moneyness (K/S0): **{k_man/s_man:.6f}** | Tiempo (T): **{t_man:.6f} años** ({dias_man:.1f} días)")

    # Cálculo simultáneo de Call y Put con la volatilidad ingresada
    call_res = bs_greeks(s_man, k_man, t_man, r_man, iv_man, "Call")
    put_res = bs_greeks(s_man, k_man, t_man, r_man, iv_man, "Put")

    st.markdown("### 📊 Resultados de Valoración y Griegas (Call vs Put)")
    df_greeks = pd.DataFrame({
        "Métrica / Griega": [
            "Prima Teórica BS ($)",
            "Valor Intrínseco ($)",
            "Valor Temporal ($)",
            "Delta (Δ)",
            "Gamma (Γ)",
            "Vega (+1% IV) ($)",
            "Theta Diario ($/día)",
            "Theta Anual ($/año)",
            "Rho (+1% tasa r) ($)"
        ],
        "CALL Europea": [
            f"${call_res['price']:.4f}",
            f"${max(0.0, s_man - k_man):.4f}",
            f"${call_res['price'] - max(0.0, s_man - k_man):.4f}",
            f"{call_res['delta']:.4f}",
            f"{call_res['gamma']:.6f}",
            f"${call_res['vega_1pct']:.4f}",
            f"${call_res['theta_daily']:.4f}",
            f"${call_res['theta_annual']:.4f}",
            f"${call_res['rho_1pct']:.4f}"
        ],
        "PUT Europea": [
            f"${put_res['price']:.4f}",
            f"${max(0.0, k_man - s_man):.4f}",
            f"${put_res['price'] - max(0.0, k_man - s_man):.4f}",
            f"{put_res['delta']:.4f}",
            f"{put_res['gamma']:.6f}",
            f"${put_res['vega_1pct']:.4f}",
            f"${put_res['theta_daily']:.4f}",
            f"${put_res['theta_annual']:.4f}",
            f"${put_res['rho_1pct']:.4f}"
        ]
    })
    st.table(df_greeks)

    # Verificación de Paridad Put-Call
    paridad_lhs = call_res['price'] - put_res['price']
    paridad_rhs = s_man - k_man * np.exp(-r_man * t_man)
    st.info(f"⚖️ **Verificación Paridad Put-Call ($C - P = S_0 - K e^{{-rT}}$):** Izquierda = `${paridad_lhs:.4f}` | Derecha = `${paridad_rhs:.4f}`")

    st.divider()
    st.subheader("🚨 Auditoría de Arbitraje e IV Implícita desde Prima de Mercado")
    st.markdown("Ingresa la prima real que cotiza el bróker/mercado para extraer su **IV exacta** y detectar si el contrato está barato, caro o violando límites de no-arbitraje.")

    arb_c1, arb_c2 = st.columns(2)
    with arb_c1:
        tipo_arb = st.selectbox("Contrato observado en mercado:", ["Call", "Put"], key="tipo_arb")
    with arb_c2:
        default_mkt = call_res['price'] if tipo_arb == "Call" else put_res['price']
        mkt_price_obs = st.number_input("Prima observada en mercado ($)", min_value=0.01, value=float(round(default_mkt, 2)), step=0.10, format="%.4f")

    # Límites de arbitraje
    if tipo_arb == "Call":
        lower_bound = max(0.0, s_man - k_man * np.exp(-r_man * t_man))
        upper_bound = s_man
        theo_ref = call_res['price']
    else:
        lower_bound = max(0.0, k_man * np.exp(-r_man * t_man) - s_man)
        upper_bound = k_man * np.exp(-r_man * t_man)
        theo_ref = put_res['price']

    iv_observada = find_implied_volatility_robust(s_man, k_man, t_man, r_man, mkt_price_obs, tipo_arb)
    spread_precio = mkt_price_obs - theo_ref

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Prima Teórica (con tu σ)", f"${theo_ref:.4f}")
    a2.metric("Prima Mercado", f"${mkt_price_obs:.4f}", delta=f"{spread_precio:+.4f} vs Teórico")
    a3.metric("IV Implícita del Mercado", f"{iv_observada*100:.2f}%" if not np.isnan(iv_observada) else "Violación Arbitraje")
    a4.metric("Spread de Volatilidad", f"{(iv_observada - iv_man)*100:+.2f}%" if not np.isnan(iv_observada) else "N/A")

    if mkt_price_obs < lower_bound:
        st.error(f"🔥 **ARBITRAJE PURO DETECTADO:** La prima de mercado (${mkt_price_obs:.4f}) es menor al límite inferior teórico (${lower_bound:.4f}). Comprar la opción y cubrir con el subyacente genera ganancia libre de riesgo.")
    elif mkt_price_obs > upper_bound:
        st.error(f"🔥 **ARBITRAJE PURO DETECTADO:** La prima de mercado (${mkt_price_obs:.4f}) supera la cota superior teórica (${upper_bound:.4f}). Vender la opción genera ganancia libre de riesgo.")
    elif abs(spread_precio) > 0.05:
        if spread_precio > 0:
            st.warning(f"📈 **Contrato Sobrevalorado (Caro):** El mercado cobra **${spread_precio:.4f}** por encima de tu valoración teórica (IV mercado `{iv_observada*100:.2f}%` vs tu IV `{iv_man*100:.2f}%`). Sesgo favorable a **vender volatilidad**.")
        else:
            st.success(f"📉 **Contrato Infravalorado (Barato):** El mercado cotiza **${abs(spread_precio):.4f}** por debajo de tu valoración teórica (IV mercado `{iv_observada*100:.2f}%` vs tu IV `{iv_man*100:.2f}%`). Sesgo favorable a **comprar volatilidad**.")
    else:
        st.info("✅ **Precio en equilibrio:** La prima de mercado está alineada con tu volatilidad teórica.")

# =============================================================
# PESTAÑA 3: TRADUCTOR DÍAS <-> AÑOS Y CALCULADORA DE MONEYNESS
# =============================================================
with tab_tools:
    st.subheader("🛠️ Herramientas Cuantitativas Auxiliares")
    t_col1, t_col2 = st.columns(2)

    # 1. Traductor Días <-> Años
    with t_col1:
        st.markdown("### ⏱️ Traductor Días ↔ Años ($T$)")
        base_dias = st.selectbox("Convención de conteo de días:", [365.25, 365.0, 252.0], index=0, help="Tu código original usa 365.25 días calendario.")
        dir_tiempo = st.radio("Dirección de conversión:", ["Días → Años (T)", "Años (T) → Días"], horizontal=True)

        if dir_tiempo == "Días → Años (T)":
            dias_in = st.number_input("Número de días:", min_value=0.0, value=32.0, step=1.0)
            t_out = dias_in / base_dias
            st.success(f"**T = {t_out:.8f} años** (para copiar directo en fórmulas BS)")
        else:
            t_in = st.number_input("Tiempo T en años:", min_value=0.0, value=0.087611225, step=0.01, format="%.8f")
            dias_out = t_in * base_dias
            st.success(f"**Equivale a {dias_out:.2f} días**")

    # 2. Calculadora de Moneyness
    with t_col2:
        st.markdown("### 🎯 Calculadora de Moneyness")
        s_mon = st.number_input("Precio Spot del Subyacente (S0):", min_value=0.01, value=833.59, step=1.0, format="%.4f", key="s_mon")
        modo_mon = st.radio("¿Qué deseas calcular?", ["Tengo Strike (K) → Calcular Moneyness", "Tengo Moneyness (K/S0) → Calcular Strike (K)"], horizontal=True)

        if modo_mon == "Tengo Strike (K) → Calcular Moneyness":
            k_mon = st.number_input("Strike (K):", min_value=0.01, value=830.00, step=1.0, format="%.4f", key="k_mon")
            m_ks = k_mon / s_mon
            m_sk = s_mon / k_mon
            log_m = np.log(k_mon / s_mon)

            if abs(m_ks - 1.0) < 0.005:
                estado_m = "ATM (At-The-Money)"
            elif m_ks < 1.0:
                estado_m = "ITM para Call / OTM para Put"
            else:
                estado_m = "OTM para Call / ITM para Put"

            st.success(
                f"- **Moneyness (K / S0):** `{m_ks:.8f}` ({m_ks*100:.2f}%)\n"
                f"- **Inverso (S0 / K):** `{m_sk:.8f}`\n"
                f"- **Log-Moneyness ln(K / S0):** `{log_m:.8f}`\n"
                f"- **Clasificación:** {estado_m}"
            )
        else:
            m_target = st.number_input("Moneyness objetivo (K / S0):", min_value=0.01, max_value=5.0, value=0.99569333, step=0.01, format="%.8f")
            k_calc = m_target * s_mon
            st.success(
                f"- **Strike correspondiente (K):** `${k_calc:.4f}`\n"
                f"- **Distancia al Spot:** `${k_calc - s_mon:+.4f}` ({(m_target - 1.0)*100:+.2f}%)"
            )
