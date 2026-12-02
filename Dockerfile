FROM python:3.12-slim

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 \
 && pip install --no-cache-dir \
      numpy==2.3.4 \
      pandas==2.3.3 \
      scipy==1.16.3 \
      statsmodels==0.14.5 \
      matplotlib==3.10.7 \
      nflows==0.14

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

COPY python_scripts/*.py /app/python_scripts/
WORKDIR /app/python_scripts

CMD ["python", "run_mc.py", "--help"]
