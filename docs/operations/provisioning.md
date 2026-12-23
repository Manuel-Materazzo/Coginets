# Provisioning

No infrastructure-as-code exists. A deployment is one container, or one Python process.

## Local

Needs Python 3.10. From the repository root:

```sh
pip install -r src/requirements-dev.txt   # or requirements.txt without tests and extras
python -m src.main                        # or: python -m src.main_ensemble
uvicorn src.api:app --port 8080
```

The text helpers need one extra download: `python -m nltk.downloader stopwords`.

## Docker

| Image recipe | What it does | When |
|---|---|---|
| `Dockerfile` | Trains the example model in a build stage, copies only the artifacts into the runtime stage | Default, and what CI publishes |
| `Dockerfile-pretrained` | Copies your existing `target/` folder; needs BuildKit | Your own or notebook-made artifacts |

```sh
docker compose up                                        # build with the default recipe and run
docker build -f Dockerfile-pretrained -t coginets .      # after training locally
```

Notes:

- The default build copies only the example training CSV. If your training reads other files, add them to the recipe and to `.dockerignore`.
- The default build runs the single-model script, not the ensemble one.
- Training uses one thread per fit inside the build, to avoid severe slowdowns on many-core hosts.

## Published image

```sh
docker run -d -p 8080:8080 ghcr.io/manuel-materazzo/coginets:latest
```

Images are `linux/amd64` only ([ADR 0003](../adr/0003-train-inside-the-image-build.md)).
