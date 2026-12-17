.PHONY: sync features training inference frontend monitoring test

# Install / update all dependencies from uv.lock
sync:
	uv sync

# generates a new batch of features and stores them in the feature store
features:
	uv run python scripts/feature_pipeline.py

# trains a new model and stores it in the model registry
training:
	uv run python scripts/training_pipeline.py

# generates predictions and stores them in the feature store
inference:
	uv run python scripts/inference_pipeline.py

# starts the live prediction dashboard
frontend:
	uv run streamlit run src/frontend.py

# starts the monitoring dashboard
monitoring:
	uv run streamlit run src/frontend_monitoring.py

# runs import health checks and deprecation audit (no API keys required)
test:
	uv run pytest tests/test_imports.py
