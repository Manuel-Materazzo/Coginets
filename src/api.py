import pickle
import json
import uvicorn
import pandas as pd
from pydoc import locate
from typing import List, Type
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import create_model
from typing import Any, Dict

from pydantic.main import ModelT

from src.pipelines.dt_pipeline import DTPipeline
from src.preprocessors.data_preprocessor import DataPreprocessor
from src.utils.paths import get_target_dir

with open(get_target_dir() / "model.pkl", "rb") as f:
    model = pickle.load(f)
with open(get_target_dir() / "preprocessor.pkl", "rb") as f:
    preprocessor: DataPreprocessor = pickle.load(f)
with open(get_target_dir() / "pipeline.pkl", "rb") as f:
    pipeline: DTPipeline = pickle.load(f)

# Load configuration file
with open(get_target_dir() / 'data-model.json', 'r') as f:
    config = json.load(f)


def create_pydantic_data_model(model_config: Dict[str, Any]) -> Type[ModelT]:
    fields = model_config['fields']
    model_type = create_model(
        'InputData',
        **{name: (locate(type_name), ...) for name, type_name in fields.items()}
    )
    return model_type


# Generate the data model from config
InputData = create_pydantic_data_model(config)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict", response_model=List[float])
async def predict_post(datas: List[InputData]):
    try:
        dataframe = pd.DataFrame([data.model_dump() for data in datas])
        preprocessor.preprocess_data(dataframe)
        processed_data = pipeline.transform(dataframe)
        return model.predict(processed_data).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
