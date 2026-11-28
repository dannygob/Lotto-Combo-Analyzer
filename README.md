# 🧬 Lotto-Combo-Analyzer

> **Framework analítico y de investigación estadística / neuronal para loterías (La Primitiva, Euromillones y sorteos personalizados)**
>
> Stack: **React 19 + TypeScript + Tailwind CSS v4 + Vite 6 + Express 5 (`server.ts`)**

---

## ⚡ Manual Paso a Paso para Arrancar desde Cero (Modo Copy-Paste)

Esta aplicación **no necesita base de datos externa, ni Docker, ni claves de API (`.env`)**. Funciona lista para usar con Node.js y guarda los sorteos automáticamente en `data/lotto_store.json`.

### Paso 1: Verifica que tienes Node.js instalado (v20+ o v22+)

Abre tu terminal (Mac/Linux Terminal o Windows PowerShell / Git Bash) y ejecuta:

```bash
node -v
npm -v
```

> **Requisito mínimo:** Node.js **v20.19+** o **v22.6+** (recomendado **v22 LTS**).  
> Si `node -v` falla o muestra una versión menor a v20, descárgalo e instálalo desde [nodejs.org](https://nodejs.org/) antes de continuar.

---

### Paso 2: Clona el repositorio y entra en la carpeta

*(Si ya descargaste o descomprimiste la carpeta del proyecto, abre la terminal dentro de ella y salta al **Paso 3**).*

```bash
git clone <URL_DEL_REPOSITORIO>
cd <NOMBRE_DE_LA_CARPETA>
```

Comprueba que estás en la raíz correcta listando el `package.json`:

```bash
ls package.json server.ts
```

---

### Paso 3: Instala las dependencias

Copia y pega este comando (tardará unos segundos):

```bash
npm install
```

*(Si tienes `bun` instalado y prefieres usarlo, `bun install` también es compatible con `bun.lock`, aunque `npm install` es el método estándar).*

---

### Paso 4: Arranca la aplicación en modo Desarrollo

```bash
npm run dev
```

Cuando veas en la consola el mensaje:

```text
Server listening on http://0.0.0.0:3000
```

Abre tu navegador y entra a:

👉 **`http://localhost:3000`**

> **Nota importante:** No ejecutes `vite` por separado. El comando `npm run dev` levanta **Express + Vite juntos en el puerto `3000`** (`tsx server.ts`), incluyendo las rutas `/api/*` para persistencia local y sincronización CSV.

---

### Paso 5: Verificación rápida (opcional, en otra terminal)

Para comprobar que el servidor backend responde correctamente:

```bash
curl http://localhost:3000/api/health
```

Deberías recibir una respuesta JSON similar a:

```json
{"ok":true,"timestamp":"2026-11-25T12:00:00.000Z"}
```

---

## 🚀 Modo Producción (Compilar y Ejecutar)

Si quieres generar el bundle optimizado de producción y servirlo desde Express:

### En Linux / macOS / Git Bash

```bash
npm install
npm run build
NODE_ENV=production npm start
```

### En Windows PowerShell

```powershell
npm install
npm run build
$env:NODE_ENV="production"; npm start
```

### En Windows CMD

```cmd
npm install
npm run build
set NODE_ENV=production && npm start
```

Luego abre **`http://localhost:3000`**.

---

## 🛠️ Solución Rápida a Problemas Comunes (Copy-Paste)

| Problema | Causa probable | Solución rápida |
| :--- | :--- | :--- |
| **`Error: listen EADDRINUSE: address already in use :::3000`** | Ya hay otro proceso usando el puerto `3000`. | Arranca en otro puerto:<br>**Mac/Linux:** `PORT=3001 npm run dev`<br>**PowerShell:** `$env:PORT=3001; npm run dev` |
| **`Unknown file extension ".ts"` al hacer `npm start`** | Tu versión de Node es inferior a `v22.6` y no ejecuta `.ts` nativamente. | Actualiza a Node v22 LTS **o** ejecuta:<br>`NODE_ENV=production npx tsx server.ts` |
| **`tsx: command not found` o módulos faltantes** | No se instalaron las dependencias o falló `node_modules`. | Borra e reinstala limpio:<br>`rm -rf node_modules && npm install` |
| **Cambios en TypeScript o compilación fallida** | Validación de tipos estricta. | Comprueba tipos y build con:<br>`npm run lint && npm run build` |
| **Quieres reiniciar los datos al estado de fábrica** | Estado guardado en `data/lotto_store.json`. | Con el servidor corriendo ejecuta:<br>`curl -X DELETE http://localhost:3000/api/state`<br>y recarga la página. |

---

## ⚙️ Variables de Entorno Disponibles (Todas Opcionales)

No necesitas crear ningún archivo `.env` para arrancar. Si deseas personalizar el servidor:

- `PORT`: Puerto HTTP del servidor (por defecto `3000`).
- `NODE_ENV`: Usa `production` después de `npm run build` para servir la carpeta `dist/`.

---

## 💾 Datos Pre-cargados y Persistencia

Al arrancar, la aplicación carga y persiste el estado en disco local mediante la API del servidor (`/api/state`):

- `data/lotto_store.json` — Almacén JSON persistente con los sorteos históricos, configuraciones de loterías y perfiles (incluye datos reales pre-cargados de **La Primitiva** y **Euromillones**).
- `data/euromillones_synced.csv` — Caché CSV de sincronización remota de Euromillones cuando usas la sincronización automática.

---

## 🧩 Estructura de Pestañas y Capacidades Principales

1. **📊 Dashboard (`DashboardTab`)**: Gestión de loterías, reglas de sorteos, historial activo y próximo sorteo.
2. **📜 Historial y CSV (`HistoryTab`)**: Exploración de sorteos, filtros, importación/mapeo flexible de archivos CSV y sincronización de datos reales.
3. **📈 Gráficos y Estadística (`ChartsTab`)**: Frecuencias absolutas/relativas, Z-Scores, calor/frío, sumas, paridad y distribuciones por pool.
4. **🧪 Alpha Lab (`AlphaLabTab`)**: Reglas de asociación (Apriori / Lift), clustering K-Means + método del codo, matrices de correlación y comparativa de modelos base.
5. **🧠 Red Neuronal CycleNet (`NeuralNetTab`)**:
   - Encoder neuronal por bola + Multi-Head Cross-Number Self-Attention + AdamW (`bagging` multi-semilla `1x / 3x`).
   - Entrenamiento causal con *Early Stopping*, *Temperature Scaling*, auditoría de falsos positivos **FDR Benjamini-Hochberg** y segmentación automática de cambio de régimen histórico (ej. cambio de estrellas Euromillones 11→12 en 2016).
   - Optimizador combinatorio **Wheeling `t-si-m`** por cobertura exacta de pares y tríos + puntuación **EV Anti-Popularidad** (evita sesgos de fechas/cumpleaños, múltiplos y secuencias populares) + **Auditor de Boleto Propio** + exportación `TXT / CSV`.
6. **⏱️ Backtest (`BacktestTab`)**: Validación temporal *walk-forward* sin fuga futura (*zero-leak OOS*) frente al suelo uniforme teórico.
7. **⚙️ Configuración (`ConfigTab`)**: Preferencias de interfaz e idioma (`es`, `en`, `fr`, `de`).

---

## 📜 Scripts Disponibles (`package.json`)

```bash
npm run dev      # Arranca servidor Express + Vite en modo desarrollo (puerto 3000)
npm run lint     # Comprueba errores de TypeScript (tsc --noEmit)
npm run build    # Compila TypeScript y genera el bundle de producción en dist/
npm start        # Ejecuta server.ts en Node (usar con NODE_ENV=production tras npm run build)
```

---

## 🔬 Aviso Científico

En sorteos físicos justos e independientes, cada combinación tiene exactamente la misma probabilidad teórica de salir ($p_0 = K/D$). Los modelos estadísticos y neuronales incluidos son herramientas de análisis empírico y verificación fuera de muestra (*OOS*), mientras que el optimizador **Wheeling** mejora la eficiencia combinatoria de cobertura entre múltiples boletos y el filtro **EV Anti-Popularidad** reduce la probabilidad de compartir premio en caso de acierto.
