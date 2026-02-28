from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
import pickle

app = FastAPI()

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    age: float = Form(...),
    balance: float = Form(...),
    duration: float = Form(...),
    campaign: float = Form(...),
    previous: float = Form(...)
):
    
    input_data = np.array([[age, balance, duration, campaign, previous]])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        result = "Customer Will Subscribe Deposit ✅"
    else:
        result = "Customer Will NOT Subscribe ❌"

    return templates.TemplateResponse(
        "index.html",
        {"request": request, "prediction": result}
    )