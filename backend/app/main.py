from fastapi import FastAPI
from app.routes.upload import router as upload_router
from app.routes.train import router as train_router

app = FastAPI()

app.include_router(upload_router)
app.include_router(train_router)

@app.get("/")
def home():
    return {"message": "AutoML API Running"}