"""
FastAPI inference server for the artifacts in the target directory (see get_target_dir).

`create_app(target_dir)` builds an app. The module attribute `app`, used by `uvicorn api:app` (from src/) and
`uvicorn src.api:app` (from the repo root), is built on first access, so importing this module needs no artifacts.

Environment variables:
    COGINETS_CORS_ORIGINS: comma-separated allowed origins (default: *).
    COGINETS_MAX_BATCH: maximum number of rows per /predict request (default: 1000).

The artifacts are pickles, which can run code when loaded: only serve a target directory you trust.
"""
import json
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, conlist, create_model

from src.pipelines.dt_pipeline import DTPipeline
from src.preprocessors.data_preprocessor import DataPreprocessor
from src.utils.manifest import ArtifactMismatchError, verify_manifest
from src.utils.paths import get_target_dir

_FIELD_TYPES: dict[str, type] = {'int': int, 'float': float, 'str': str, 'bool': bool, 'datetime': datetime}

_logger = logging.getLogger(__name__)


def create_pydantic_data_model(model_config: dict[str, Any]) -> type[BaseModel]:
    """
    Builds the schema of one input row. Every field may be null or left out: the pipeline imputes it.
    Unknown fields are rejected, so that a misspelled one isn't imputed.
    :param model_config: content of data-model.json.
    :raises ValueError: if a field has an unknown type.
    """
    fields = {}
    for name, type_name in model_config['fields'].items():
        if type_name not in _FIELD_TYPES:
            raise ValueError(f"Unknown type '{type_name}' of field '{name}' in the data model, "
                             f"expected one of: {', '.join(_FIELD_TYPES)}")
        fields[name] = (_FIELD_TYPES[type_name] | None, None)
    return create_model('InputData', __config__=ConfigDict(extra='forbid'), **fields)


def _to_dataframe(rows: list[BaseModel], field_types: dict[str, str]) -> pd.DataFrame:
    dataframe = pd.DataFrame([row.model_dump() for row in rows], columns=list(field_types))
    # a column that is null in every row of the request has no type of its own
    for name, type_name in field_types.items():
        if type_name == 'datetime':
            dataframe[name] = pd.to_datetime(dataframe[name])
        elif type_name in ('int', 'float') and dataframe[name].dtype == object:
            dataframe[name] = dataframe[name].astype('float64')
        elif type_name in ('str', 'bool') and dataframe[name].dtype == object:
            # training data marks missing values with NaN, which imputers don't treat like None
            dataframe[name] = dataframe[name].where(dataframe[name].notna(), np.nan)
    return dataframe


def _load_pickle(path: Path) -> Any:
    with open(path, 'rb') as file:
        return pickle.load(file)


def create_app(target_dir: Path | str | None = None) -> FastAPI:
    """
    Loads the artifacts and builds the inference app.
    :param target_dir: directory with the artifacts, get_target_dir() if None.
    :raises ArtifactMismatchError: if the artifacts don't match their manifest.
    :raises FileNotFoundError: if a model that takes transformed rows has no pipeline.pkl.
    """
    target_dir = Path(target_dir) if target_dir is not None else get_target_dir()
    max_batch = int(os.environ.get('COGINETS_MAX_BATCH', '1000'))
    origins = os.environ.get('COGINETS_CORS_ORIGINS', '*').split(',')

    manifest = verify_manifest(target_dir)
    model = _load_pickle(target_dir / 'model.pkl')
    preprocessor: DataPreprocessor = _load_pickle(target_dir / 'preprocessor.pkl')
    # models saved before ADR 0010 take transformed rows, and come with the pipeline in a file of their own
    pipeline: DTPipeline | None = None
    if not getattr(model, 'takes_raw_rows', False):
        if not (target_dir / 'pipeline.pkl').is_file():
            raise FileNotFoundError(f"The model in {target_dir} takes transformed rows, but pipeline.pkl is missing")
        if manifest is not None and 'pipeline.pkl' not in manifest['artifacts']:
            raise ArtifactMismatchError(f"pipeline.pkl in {target_dir} is not listed in its manifest, so it can't be "
                                        f"verified: call save_manifest() after saving it")
        pipeline = _load_pickle(target_dir / 'pipeline.pkl')
    with open(target_dir / 'data-model.json', 'r', encoding='utf-8') as file:
        config = json.load(file)

    input_data = create_pydantic_data_model(config)

    app = FastAPI()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in origins if origin.strip()],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "manifest": manifest}

    # not async: FastAPI runs it in a thread pool, so predicting doesn't block other requests
    @app.post("/predict", response_model=list[float])
    def predict_post(datas: conlist(input_data, min_length=1, max_length=max_batch)) -> Any:
        try:
            dataframe = _to_dataframe(datas, config['fields'])
            preprocessor.preprocess_data(dataframe)
            if pipeline is not None:
                dataframe = pipeline.transform(dataframe)
            return np.asarray(model.predict(dataframe)).tolist()
        except (ValueError, OverflowError):
            _logger.warning("Rejected prediction input", exc_info=True)
            raise HTTPException(status_code=400, detail="Invalid input data")
        except Exception:
            _logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed")

    return app


def __getattr__(name: str) -> Any:
    if name != 'app':
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()['app'] = create_app()
    return globals()['app']


if __name__ == "__main__":
    uvicorn.run(create_app(), host="0.0.0.0", port=8080)
