import uvicorn
from app.api.main import api_app

if __name__ == "__main__":
    uvicorn.run("app.api.main:api_app", host="0.0.0.0", port=1459, reload=True)
