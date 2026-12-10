# 📈 Superficie de Volatilidad Implícita 3D en Streamlit

Aplicación web interactiva desarrollada en **Python** y **Streamlit** para descargar cadenas de opciones financieras en tiempo real, calcular la **Volatilidad Implícita** mediante métodos numéricos híbridos (**Newton-Raphson** + **Bisección**) sobre el modelo de **Black-Scholes-Merton**, y reconstruir la **Superficie de Volatilidad 3D** suavizada mediante **Procesos Gaussianos (Gaussian Process Regression)**.

---

## ✨ Características Principales

- **Datos de Mercado en Tiempo Real:** Descarga automática de cadenas de opciones (Calls y Puts) y precios *Spot* ($S_0$) mediante la API de `yfinance`.
- **Filtros de Liquidez Configurables:** Control dinámico desde la barra lateral sobre días mínimos al vencimiento, rango de *Moneyness* ($K / S_0$), precio mínimo de cotización (*Mid-Price* / *Last Price*) y tipo de contrato.
- **Solver Numérico Robusto:** Cálculo de volatilidad implícita combinando el algoritmo analítico de **Newton-Raphson** (usando *Vega*) con respaldo automático del **Método de Bisección** para garantizar la convergencia en opciones profundas *In-The-Money* o *Out-Of-The-Money*.
- **Interpolación 3D con Machine Learning:** Ajuste de superficie continua sobre puntos discretos dispersos utilizando `GaussianProcessRegressor` con kernel RBF.
- **Visualización Interactiva:** Gráfico tridimensional rotatorio y con zoom en **Plotly** para inspeccionar el *Volatility Smile / Skew* y la *Estructura Temporal (Term Structure)*.
- **Simulador Puntual de Contratos:** Interpolación sobre la superficie generada para estimar la volatilidad implícita ($\sigma$), el precio teórico Black-Scholes y el **Delta ($\Delta$)** para cualquier combinación de *Strike* y días al vencimiento.

---

## 🛠️ Requisitos e Instalación

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/tu-usuario/superficie-volatilidad-3d.git](https://github.com/tu-usuario/superficie-volatilidad-3d.git)
   cd superficie-volatilidad-3d
