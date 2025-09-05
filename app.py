from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi import Form
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from prometheus_client import CONTENT_TYPE_LATEST
from starlette.responses import Response
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import time
import psutil, os

app = FastAPI()

# Load a dummy AI model
iris = load_iris()
X, y = iris.data, iris.target # type: ignore
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# --- Prometheus metrics ---
REQUEST_COUNT = Counter("app_requests_total", "Total requests", ["method", "endpoint"])
REQUEST_LATENCY = Histogram("app_request_latency_seconds", "Request latency", ["endpoint"])
MEMORY_USAGE = Gauge("app_memory_usage", "Fake memory usage (grows over time)")
ERROR_COUNT = Counter("app_errors_total", "Total errors", ["endpoint"])

# --- Intentional memory leak ---
leak_storage = []

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time

    endpoint = request.url.path
    REQUEST_COUNT.labels(request.method, endpoint).inc()
    REQUEST_LATENCY.labels(endpoint).observe(process_time)

    return response


@app.get("/predict")
def predict(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float):
    try:
        if sepal_length < 0:
            raise ValueError("Negative input not allowed")
        
        data = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = model.predict(data)[0]

        leak_storage.append("x" * 10**6)  # real leak
        process = psutil.Process(os.getpid())
        MEMORY_USAGE.set(process.memory_info().rss / 1024 / 1024)  # MB

        return {"prediction": int(prediction)}
    except Exception as e:
        ERROR_COUNT.labels("/predict").inc()
        return {"error": str(e)}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- UI endpoints ---
@app.get("/ui", response_class=HTMLResponse)
def ui_form():
    return """
    <html>
        <head>
            <title>Iris Prediction Form</title>
        </head>
        <body>
            <h2>Iris Prediction</h2>
            <form action="/ui/predict" method="post">
                <label>Sepal Length:</label>
                <input type="number" step="any" name="sepal_length" required><br>
                <label>Sepal Width:</label>
                <input type="number" step="any" name="sepal_width" required><br>
                <label>Petal Length:</label>
                <input type="number" step="any" name="petal_length" required><br>
                <label>Petal Width:</label>
                <input type="number" step="any" name="petal_width" required><br>
                <button type="submit">Predict</button>
            </form>
        </body>
    </html>
    """


@app.post("/ui/predict", response_class=HTMLResponse)
def ui_predict(
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    # Call the prediction logic
    try:
        if sepal_length < 0:
            raise ValueError("Negative input not allowed")
        data = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = model.predict(data)[0]
        leak_storage.append("x" * 10**6)
        process = psutil.Process(os.getpid())
        MEMORY_USAGE.set(process.memory_info().rss / 1024 / 1024)
        result_html = f"""
        <html>
            <head><title>Prediction Result</title></head>
            <body>
                <h2>Prediction Result</h2>
                <p>Predicted class: <b>{int(prediction)}</b></p>
                <a href="/ui">Try again</a>
            </body>
        </html>
        """
        return result_html
    except Exception as e:
        ERROR_COUNT.labels("/predict").inc()
        return f"""
        <html>
            <head><title>Error</title></head>
            <body>
                <h2>Error</h2>
                <p>{str(e)}</p>
                <a href="/ui">Back to form</a>
            </body>
        </html>
        """