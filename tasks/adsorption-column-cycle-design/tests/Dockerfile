FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

# Test tooling, pinned and baked into the image (nothing is installed at run time).
RUN pip install --no-cache-dir \
    pytest==8.4.1 \
    pytest-json-ctrf==0.3.5 \
    iniconfig==2.3.1 \
    packaging==26.3 \
    pluggy==1.6.0 \
    pygments==2.21.0

# The cycle design is re-simulated in tests/plant.py with the same numerical stack as the agent.
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    scipy==1.13.0

ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Parent directory of the declared artifacts, and the log directory.
RUN mkdir -p /root/results /logs/verifier

# Test suite plus truth (tests/truth/); the agent image never contains these files.
COPY . /tests/
