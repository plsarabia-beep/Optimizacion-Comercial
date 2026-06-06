
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(layout="wide")
st.title("Asignación Óptima de Presupuesto Comercial")
st.write("Modelo basado en Markowitz aplicado a canales comerciales.")

st.sidebar.header("Configuración")
n_sim = st.sidebar.slider("Número de simulaciones", 1000, 50000, 10000)
presupuesto = st.sidebar.number_input("Presupuesto total", min_value=0.0, value=100000.0)

uploaded_file = st.file_uploader("Cargar archivo Excel", type=["xlsx"])

if uploaded_file is None:
    st.info("Por favor cargue un archivo para continuar")

else:
    try:
        df = pd.read_excel(uploaded_file)
        df = df.dropna()
        df.iloc[:,1:] = df.iloc[:,1:].apply(pd.to_numeric)

        roi = df.iloc[:,1:]

        mean_returns = roi.mean()
        cov_matrix = roi.cov()

        st.subheader("ROI esperado y riesgo")
        stats = pd.DataFrame({
            'ROI Esperado': mean_returns,
            'Riesgo': roi.std()
        })
        st.dataframe(stats)

        st.subheader("Matriz de correlación")
        corr = roi.corr()
        st.dataframe(corr)
        fig_corr = px.imshow(corr, text_auto=True)
        st.plotly_chart(fig_corr)

        st.subheader("Matriz de covarianza")
        st.dataframe(cov_matrix)
        fig_cov = px.imshow(cov_matrix, text_auto=True)
        st.plotly_chart(fig_cov)

        results = []
        weights_record = []

        for _ in range(n_sim):
            weights = np.random.random(len(mean_returns))
            weights /= np.sum(weights)

            ret = np.dot(weights, mean_returns)
            risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            sharpe = ret / risk if risk != 0 else 0

            results.append([ret, risk, sharpe])
            weights_record.append(weights)

        results = np.array(results)
        max_idx = np.argmax(results[:,2])

        opt_weights = weights_record[max_idx]
        opt_return, opt_risk, opt_sharpe = results[max_idx]

        st.subheader("Cartera óptima")
        st.metric("ROI esperado", round(opt_return, 3))
        st.metric("Riesgo", round(opt_risk, 3))
        st.metric("Sharpe", round(opt_sharpe, 3))

        alloc = pd.Series(opt_weights, index=mean_returns.index)
        alloc_df = alloc * presupuesto

        st.subheader("Asignación óptima")
        st.dataframe(pd.DataFrame({
            'Peso': alloc,
            'Monto': alloc_df
        }))

        fig_pie = px.pie(values=alloc, names=alloc.index, hole=0.4)
        st.plotly_chart(fig_pie)

        fig = px.scatter(x=results[:,1], y=results[:,0], color=results[:,2],
                         labels={'x':'Riesgo','y':'ROI'})
        fig.add_scatter(x=[opt_risk], y=[opt_return], mode='markers', marker=dict(color='red', size=12))
        st.plotly_chart(fig)

    except Exception as e:
        st.error(f"Error: {e}")
