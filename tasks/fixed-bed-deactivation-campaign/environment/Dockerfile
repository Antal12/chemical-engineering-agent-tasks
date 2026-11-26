FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    scipy==1.13.0

# The container has 2 CPUs: numerical libraries start with at most 2 threads each.
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

WORKDIR /root

# Laboratory data and the industrial-bed specification only.
COPY data /root/data
RUN mkdir -p /root/results
