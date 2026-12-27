# Headless Mario Kart 64 environment. No display server, no GPU.
#
#   docker build -t mk64-env .
#   docker run --rm -v ./cores:/app/cores:ro -v ./roms:/app/roms:ro -v ./outputs:/app/outputs mk64-env
#
# Mount the verified core and ROM when running the image.
# Build with --build-arg EXTRAS=train,test for torch and the training scripts.
FROM python:3.12-slim

ARG EXTRAS=test
WORKDIR /app
COPY pyproject.toml ./
COPY mk64_env ./mk64_env
COPY scripts ./scripts
COPY tests ./tests
COPY src ./src
COPY colab ./colab
COPY train_sac.py train_bc.py multitrack_sac.py evaluate_checkpoint.py test.py grad_cam.py GetExpertData.py ReplayExpertData.py record_interventions.py ./
RUN case ",${EXTRAS}," in \
        *,train,*) python -m pip install --no-cache-dir 'torch>=2.4' --index-url https://download.pytorch.org/whl/cpu ;; \
    esac && python -m pip install --no-cache-dir -e ".[${EXTRAS}]"
RUN test ! -e /app/roms/marioKart.n64

ENV MK64_ROM=/app/roms/marioKart.n64 \
    MK64_CACHE=/app/cache
VOLUME ["/app/cores", "/app/roms", "/app/outputs", "/app/cache"]
CMD ["python", "scripts/smoke_test.py", "--out", "/app/outputs/smoke"]
