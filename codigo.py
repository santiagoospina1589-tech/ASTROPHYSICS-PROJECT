from google.colab import files
uploaded = files.upload()
from PIL import Image
import numpy as np
import os

brightness_data = []

for filename in uploaded.keys():
    try:
        img = Image.open(filename)
        gray = img.convert("L")
        gray_array = np.array(gray)
        average_brightness = gray_array.mean()


        location_name = os.path.splitext(filename)[0]

        brightness_data.append({
            'location': location_name,
            'brightness': average_brightness
        })
        print(f"Processed '{filename}': Brillo promedio = {average_brightness:.2f}")
    except Exception as e:
        print(f"Error processing '{filename}': {e}")
import pandas as pd

# Create a DataFrame from the collected brightness data
brightness_df = pd.DataFrame(brightness_data)

print("Datos de brillo promedio por ubicación:")
display(brightness_df)
import matplotlib.pyplot as plt

# Sort the DataFrame by brightness for better visualization if desired
brightness_df_sorted = brightness_df.sort_values(by='brightness')

plt.figure(figsize=(10, 6))
plt.plot(brightness_df_sorted['location'], brightness_df_sorted['brightness'], marker='o')
plt.title("Contaminación lumínica por lugar")
plt.xlabel("Ubicación")
plt.ylabel("Brillo promedio")
plt.grid(True)
plt.xticks(rotation=45, ha='right') # Rotate labels for better readability
plt.tight_layout() # Adjust layout to prevent labels from being cut off
plt.show()
from skimage.color import rgb2gray
from skimage.filters import gaussian
from skimage.exposure import equalize_adapthist
from skimage.feature import blob_log
from PIL import Image
import numpy as np
import pandas as pd
import os

# Lista para guardar los resultados
análisis_resultados = []

for filename in uploaded.keys():
    try:
        # 1. CARGA Y PREPROCESAMIENTO
        img = Image.open(filename)
        img_array = np.array(img)
        
        # Convertir a escala de grises (normalizado 0-1)
        if len(img_array.shape) == 3:
            gray = rgb2gray(img_array)
        else:
            gray = img_array / 255.0
            
        # Paso A: Reducción de ruido (Filtro Gaussiano)
        # Esto evita que el 'grano' de la foto se cuente como estrellas
        denoised = gaussian(gray, sigma=1)
        
        # Paso B: Mejora de contraste (CLAHE)
        # Hace que las estrellas resalten sobre el fondo oscuro/gris del cielo
        enhanced = equalize_adapthist(denoised, clip_limit=0.02)
        
        # 2. DETECCIÓN DE ESTRELLAS (Laplacian of Gaussian)
        # Buscamos manchas brillantes. Ajustamos el 'threshold' para fotos de móvil.
        blobs = blob_log(enhanced, min_sigma=1, max_sigma=4, num_sigma=10, threshold=0.02)
        num_estrellas = len(blobs)
        
        # 3. CÁLCULO DE CONTAMINACIÓN LUMÍNICA
        # El promedio de brillo del cielo original nos da el índice de polución
        indice_contaminacion = gray.mean() * 100
        
        análisis_resultados.append({
            'Imagen': filename,
            'Estrellas Detectadas': num_estrellas,
            'Contaminación Lumínica (%)': round(indice_contaminacion, 2)
        })
        
        print(f"Procesamiento completado para: {filename}")
        
    except Exception as e:
        print(f"Error al procesar {filename}: {e}")

# Mostrar resultados en una tabla limpia
df_final = pd.DataFrame(análisis_resultados)
display(df_final)
from skimage.color import rgb2gray
from skimage.filters import gaussian
from skimage.exposure import equalize_adapthist
from skimage.feature import blob_log
from PIL import Image
import numpy as np
import os

results = []

for filename in uploaded.keys():
    try:
        # 1. Cargar imagen y preprocesar
        img = Image.open(filename)
        img_array = np.array(img)
        
        if len(img_array.shape) == 3:
            gray = rgb2gray(img_array)
        else:
            gray = img_array / 255.0
            
        # Reducción de ruido y realce
        denoised = gaussian(gray, sigma=1)
        enhanced = equalize_adapthist(denoised, clip_limit=0.02)
        
        # 2. Detección de estrellas (LoG)
        # Ajustamos el umbral para ser más sensible en fotos de celular
        blobs = blob_log(enhanced, min_sigma=1, max_sigma=4, num_sigma=10, threshold=0.02)
        
        star_count = len(blobs)
        
        # 3. Calcular brillo (Contaminación Lumínica)
        brightness = gray.mean() * 100 # Escala 0-100
        
        results.append({
            'Archivo': filename,
            'Estrellas Detectadas': star_count,
            'Índice Contaminación (0-100)': round(brightness, 2)
        })
        
        print(f"--- Resultado para {filename} ---")
        print(f"Estrellas visibles: {star_count}")
        print(f"Nivel de luz de fondo: {round(brightness, 2)}%")
        
    except Exception as e:
        print(f"Error al procesar {filename}: {e}")

import pandas as pd
final_df = pd.DataFrame(results)
display(final_df)
