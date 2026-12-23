<div align="center">
  <div>
    <img src="resources/logo.png" width="230" alt="Warp" />
  </div>
    <h1>Coginets</h1>
  <b>
    A Python framework for training, optimizing and deploying Boosting Regressor and Classification models.
  </b><br>
<small>Simplify your fitting and deployment routine today!</small>


<hr />
<img src="https://img.shields.io/github/license/Manuel-Materazzo/Coginets?style=flat-square&logo=opensourceinitiative&logoColor=white&color=gold" alt="license">
<img src="https://img.shields.io/github/last-commit/Manuel-Materazzo/Coginets?style=flat-square&logo=git&logoColor=white&color=gold" alt="last-commit">
<img src="https://img.shields.io/github/languages/top/Manuel-Materazzo/Coginets?style=flat-square&color=gold" alt="repo-top-language">
<a href="https://codecov.io/gh/Manuel-Materazzo/Coginets" > 
 <img src="https://codecov.io/gh/Manuel-Materazzo/Coginets/graph/badge.svg?token=61Z0JEJBEU"/> 
</a>
</div>

## ☄️ Features

|     |                  Feature                   | Description                                                                                                                                                                                 |
|:----|:------------------------------------------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 🔄  | **Flexible Training & Validation Options** | Supports multiple methods for training and validating models                                                                                                                                |
| 🛠️ |      **Hyperparameter Optimization**       | Includes built-in hyperparameter tuning with options for **Grid Search**, **Bayesian optimization**, and **Optuna optimization**                                                            |
| 🎻  |            **Model ensembling**            | Provides various methods for combining predictions from multiple models to enhance accuracy, stability, and generalization..                                                                |
| ⚙️  |            **Easy Integration**            | Quickly get started with a new machine learning project by cloning or forking Coginets, you just need to defne a custom pipeline for your dataset.                                          |
| 🌐  |            **Model Deployment**            | Offers model and pipeline serialization and integrates automatically with FastAPI for serving models predictions as an API endpoint.                                                        |
| 🐳  |            **Containerization**            | Includes Dockerfile and Docker Compose configuration for straightforward deployment in any environment.                                                                                     |
| 🤖  |              **CI/CD Ready**               | GitHub Action templates included: <ul><li>🏗️ Automated Docker image build and push</li><li>🔄 Auto-merge requests to sync updates from the base repository</li></ul>                       |
| ✅   |              **Unit Testing**              | Ensures code reliability and correctness through automated unit tests. Adding tests for new modules is straightforward—just compile a configuration class, and they will be auto-generated. |
| 📏  |              **Code Quality**              | Maintains high code quality standards through SonarQube quality gate.                                                                                                                       |

## 🏠 Example project

A complete example is provided in the repository, showcasing Coginets with a home price prediction model. This example
includes:

The dataset for training
A Docker configuration for easy deployment

### 🌐 Live Preview

Check out the live preview on [Render](https://coginets-example.onrender.com/docs) and try out inference.\
Note: The live preview will cold-start as you enter the link, it could take up to 1min to fully load.

## 🚀 Getting Started

**Access the API**: After installing with the following methods, navigate to `http://localhost:8080/docs` or `http://localhost:8080/redoc` to explore the
   interactive API documentation and start making predictions!

### 🐳 Docker prebuilt

Images are published for `linux/amd64` only: the model is trained while the image is built, which is too slow under
emulation and could give each architecture a different model. On ARM hosts add `--platform linux/amd64`, or build the
image yourself.

1. **Pull the Docker Image**:
   ```sh
   docker pull ghcr.io/manuel-materazzo/coginets:latest
   ```
2. **Run the Container**:
   ```sh
   docker run -d -p 8080:8080 ghcr.io/manuel-materazzo/coginets:latest
   ```

### 🐳🔧 Docker compose self-build

1. **Run docker compose**:
   ```sh
   docker-compose up
   ```

### 🐳📦 Image with your own artifacts

`Dockerfile-pretrained` skips training and serves the content of `target/`. Fill it first (`python -m src.main`), then:

```sh
docker build -f Dockerfile-pretrained -t coginets .
```

It needs BuildKit (the default builder), which reads `Dockerfile-pretrained.dockerignore` to keep `target/` in the
build.

### 📦 Manual installation

1. **Clone Coginets repository**:
   ```sh
   git clone https://github.com/Manuel-Materazzo/Coginets.git
   cd Coginets
   ```
2. **Install the required dependencies** (Python 3.10):
   ```sh
   pip install -r src/requirements.txt
   ```
3. **Train the model and start the API**:
   ```sh
   python -m src.main
   uvicorn src.api:app --port 8080
   ```

`src/requirements.txt` holds only what training and the API need. Use `src/requirements-dev.txt` to also get the test
tools and the optional features: distributed tuning (`distributed=True`), the text utilities
(`src/utils/text_transformation_utils.py`) and the synthetic data generator (`scripts/dataset_creator.py`). `torch` is
installed from the CPU-only index; for GPU training on Linux, change the index in `src/requirements-core.txt`.

## 🌐 Inference API

`POST /predict` takes a list of rows. Every field may be `null` or left out, and the pipeline imputes it; unknown
fields are rejected with a 422. `GET /health` returns the status and a summary of the artifact manifest.

| Variable                | Default    | Description                                          |
|:------------------------|:-----------|:-----------------------------------------------------|
| `COGINETS_TARGET_DIR`   | `./target` | Directory the artifacts are saved to and loaded from |
| `COGINETS_CORS_ORIGINS` | `*`        | Comma-separated list of allowed origins              |
| `COGINETS_MAX_BATCH`    | `1000`     | Maximum number of rows per `/predict` request        |

uvicorn also reads `WEB_CONCURRENCY` (number of workers, default 1) and `FORWARDED_ALLOW_IPS` (proxies whose
`X-Forwarded-*` headers are trusted).

> [!WARNING]
> The API has **no authentication** and no rate limiting, and apart from the row cap it doesn't limit the size of the
> request body. Don't expose it to untrusted networks without a reverse proxy that adds these.

The artifacts are pickles, which can run code when loaded: only serve a target directory you trust. `main.py` and
`main_ensemble.py` write `target/manifest.json` with a SHA-256 per artifact, and the API refuses to start if a file
doesn't match it. If you save artifacts yourself, for example in a notebook, call `save_manifest()` (from
`src.utils.manifest`) afterwards. Retrain artifacts created with an earlier version of Coginets.

## 🔄 Syncing with the base repository

The `Pull and Merge from Coginets` workflow merges the base repository into a new `sync/coginets-<run id>` branch and
opens a pull request. Conflicts take the Coginets version, **except** for `src/main.py`, `src/main_ensemble.py`,
`src/pipelines/housing_prices_competition_dt_pipeline.py`, `resources/`, `.github/` and `README.md`, which are never
changed: apply upstream changes there by hand. Everything else, including the pipeline and preprocessor base classes,
is merged, so add your own pipelines to `PROTECTED_PATHS` in the workflow if Coginets has a file with the same name.
It needs the secrets `ACTIONS_PAT`, `GIT_USER_NAME` and `GIT_USER_EMAIL`. Merge the pull request with a merge commit,
so that the next sync starts from it. Older sync pull requests can be closed once a newer one exists.

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for more details.