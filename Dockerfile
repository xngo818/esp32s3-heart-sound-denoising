FROM python:3.12.11-slim-bookworm AS checks
WORKDIR /work
COPY . .
RUN python verify_results.py && python revision/check_tables.py
CMD ["python", "revision/check_tables.py"]

FROM checks AS host
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
ENV MPLBACKEND=Agg
CMD ["python", "verify_results.py"]
