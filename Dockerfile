# NearCollision (IROS 2019): evaluation of the released weights, inference only.
#
#   docker/fetch_data.sh <data>          # 2.2 GB from the authors' Google Drive
#   docker build -t osrr/aashi7__nearcollision:demo .
#   docker run --rm --init --gpus all --network none -v <data>:/data:ro osrr/aashi7__nearcollision:demo
#
# Authors' notebooks (GPU only):    ... osrr/aashi7__nearcollision:demo python docker/run_notebooks.py
# Labels of the two test files:    ... osrr/aashi7__nearcollision:demo python docker/compare_test_sets.py
# Without a GPU (slow):             ... osrr/aashi7__nearcollision:demo python docker/evaluate.py --device cpu
FROM python:3.10.18-slim-bookworm
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu118 \
      torch==2.0.1+cu118 torchvision==0.15.2+cu118 numpy==1.26.4 h5py==3.10.0 matplotlib==3.8.4 \
      opencv-python-headless==4.9.0.80
WORKDIR /opt/nearcollision
COPY test test
COPY docker/evaluate.py docker/run_notebooks.py docker/compare_test_sets.py docker/criterion.txt docker/
RUN useradd --create-home --uid 1001 demo
ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl PYTHONUNBUFFERED=1
USER demo
CMD ["python", "docker/evaluate.py"]
