
# Importar librerías
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# Insertar título
st.write('''# ODS 4: Educación de calidad en Canadá''')

# Insertar texto
st.markdown("""
Estimación del porcentaje de terminación de preparatoria 
según la inversión por alumno.
""")

# Insertar imagen
st.image('educacion_canada.png')

# Barra lateral
st.sidebar.header('Parámetro')

# Deslizador para seleccionar la inversión por alumno
inversion_input = st.sidebar.slider(
    'Inversión por alumno',
    12000,
    25000,
    18000
)

# Cargar el CSV creado en Colab
datos = pd.read_csv('ODS4Canada.csv', encoding='latin-1')

# Seleccionar las variables
X = datos[['Inversion por alumno']]
y = datos['Porcentaje de terminacion']

# Crear la regresión lineal
LR = LinearRegression()

# Ajustar la recta a los datos
LR.fit(X, y)

# Obtener pendiente e intersección
b1 = LR.coef_
b0 = LR.intercept_

# Calcular el porcentaje con la ecuación y = mx + b
porcentaje_estimado = b0 + b1[0] * inversion_input

# Obtener R²
r2 = LR.score(X, y)

# Mostrar los resultados
st.subheader('Porcentaje de terminación de preparatoria')

st.write(
    f'El porcentaje estimado de terminación es: '
    f'{porcentaje_estimado:.2f}%'
)

st.write(
    f'El coeficiente R² de la regresión es: '
    f'{r2:.2f}'
)
